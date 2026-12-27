"""Turn a form file into field readings by showing each page to the model.

Every page is rasterised from the PDF (or photo) and handed to the vision
model whole -- see page_reader. There is no OCR text pass: nothing has to
locate a printed label before the handwriting next to it can be read.
"""
import hashlib
import json
import os
import re
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import fitz
import pillow_heif
from PIL import Image

# Phone photos of the paper forms are often HEIC; without this PIL can't
# open them at all.
pillow_heif.register_heif_opener()

import consensus
import exercise_log
import page_reader

VLM_MODEL_NAME = os.environ.get("VLM_MODEL_NAME", "Qwen/Qwen2.5-VL-3B-Instruct")
MLX_MODEL_NAME = os.environ.get("MLX_MODEL_NAME", "mlx-community/Qwen2.5-VL-7B-Instruct-4bit")
HANDWRITING_ENGINES = ("mlx", "vlm")

# Bump when page_reader's prompts or page sizes change, so cached pages
# are read again.
PAGE_READER_REVISION = 3
# Bumped when only the Exercise Log reading changes: cached files then
# re-read just their log pages and keep their form reads.
LOG_READER_REVISION = 3

RENDER_ZOOM = 3.0

# Each pass shows the same page at a different size, so the two readings
# are not one image read twice; consensus.decide votes across them.
PASS_LONG_SIDES = (1600, 1280, 1920)

# Participant ID comes from the folder name (analyze_participant), so the
# handwritten one isn't asked for.
SKIP_HANDWRITTEN_KEYS = {"participant_id"}


@dataclass
class FieldRead:
    """One handwritten field, read once per pass and combined (see
    consensus.decide). readings are [pass, style, text]."""
    key: str
    label: str
    occurrence: int
    value: str
    status: str
    readings: list
    bbox: tuple = ()
    crop_path: str = ""


@dataclass
class PageResult:
    page_number: int
    image_path: str
    page_kind: str = ""
    field_reads: list = field(default_factory=list)
    log_days: list = field(default_factory=list)
    log_summary: dict = field(default_factory=dict)
    # "" when the page isn't an Exercise Log, "read" when its rows were
    # read, "table_not_located" when it is plainly a log the model returned
    # no rows for -- a page for someone to type in by hand.
    log_status: str = ""

    @property
    def text(self):
        """The handwriting read off this page, for keyword search."""
        parts = [r.value for r in self.field_reads if r.value not in (consensus.BLANK, consensus.ILLEGIBLE_TEXT)]
        parts += [d.get("running", "") for d in self.log_days]
        return "\n".join(p for p in parts if p)


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".heic", ".heif"}


class UnreadableFile(Exception):
    """A form file that can't be rendered at all -- unsupported format, or
    truncated. Raised so one bad file can be reported and skipped instead of
    taking the whole run down with it."""


def looks_like_pdf(path):
    """Whether the file really is a PDF, by signature rather than extension.

    Some forms reach us as a phone photo copy-renamed to ".pdf" (VPT014's
    weekly logs are JPEG and HEIC). Trusting the extension sends those to the
    PDF renderer, where a JPEG happens to open and a HEIC raises.
    """
    try:
        with open(path, "rb") as fh:
            return fh.read(5) == b"%PDF-"
    except OSError:
        return False


def render_pdf_to_images(pdf_path, image_dir, zoom=RENDER_ZOOM):
    pdf_path = Path(pdf_path)
    image_dir = Path(image_dir)
    image_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    doc = fitz.open(pdf_path)
    for i in range(len(doc)):
        page = doc.load_page(i)
        pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom))
        out_path = image_dir / f"page_{i + 1:02d}.png"
        pix.save(out_path)
        paths.append(out_path)
    doc.close()
    return paths


def render_file_to_images(file_path, image_dir, zoom=RENDER_ZOOM):
    """Render one form file to page PNGs, dispatching on what the file
    actually is rather than on its extension."""
    file_path = Path(file_path)
    as_pdf = looks_like_pdf(file_path) if file_path.suffix.lower() == ".pdf" \
        else file_path.suffix.lower() not in IMAGE_EXTS
    try:
        if as_pdf:
            return render_pdf_to_images(file_path, image_dir, zoom=zoom)
        image_dir = Path(image_dir)
        image_dir.mkdir(parents=True, exist_ok=True)
        out_path = image_dir / "page_01.png"
        Image.open(file_path).convert("RGB").save(out_path)
        return [out_path]
    except UnreadableFile:
        raise
    except Exception as exc:
        raise UnreadableFile(f"{file_path.name}: {type(exc).__name__}: {exc}") from exc


_mlx_model = None
_mlx_processor = None


def _load_mlx():
    """Apple-Silicon-native 4-bit-quantized 7B, via the MLX framework rather
    than transformers/torch -- a full-precision 7B (~14GB) doesn't fit
    comfortably in 16GB unified memory, but this quantizes down to ~4.5GB."""
    global _mlx_model, _mlx_processor
    if _mlx_model is None:
        from mlx_vlm import load as mlx_load

        _mlx_model, _mlx_processor = mlx_load(MLX_MODEL_NAME)
    return _mlx_model, _mlx_processor


def mlx_generate(image, prompt, max_new_tokens):
    """generate()'s image= wiring only produces real output when the prompt has
    already been through apply_chat_template(..., num_images=1) -- skipping
    that step silently drops the image and the model just asks to see one."""
    from mlx_vlm import generate
    from mlx_vlm.prompt_utils import apply_chat_template

    model, processor = _load_mlx()
    templated = apply_chat_template(processor, model.config, prompt, num_images=1)
    with tempfile.NamedTemporaryFile(suffix=".png", delete=True) as f:
        image.convert("RGB").save(f.name)
        result = generate(model, processor, templated, image=f.name,
                          max_tokens=max_new_tokens, temperature=0.0, verbose=False)
    return result.text.strip()


_vlm_processor = None
_vlm_model = None


def _load_vlm():
    global _vlm_processor, _vlm_model
    if _vlm_model is None:
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        from transformers.utils import logging as hf_logging

        hf_logging.set_verbosity_error()
        _vlm_processor = AutoProcessor.from_pretrained(VLM_MODEL_NAME)
        _vlm_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(VLM_MODEL_NAME, torch_dtype="auto")
        _vlm_model.eval()
        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
        _vlm_model.to(device)
    return _vlm_processor, _vlm_model


def _release_vlm_memory():
    """MPS's (and CUDA's) caching allocator holds freed GPU memory for reuse
    rather than returning it to the OS, and grows without bound across many
    differently-shaped calls. Call this after every generate()."""
    import torch
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    elif torch.cuda.is_available():
        torch.cuda.empty_cache()


def vlm_generate(image, prompt, max_new_tokens):
    """The transformers-based Qwen2.5-VL, for machines without MLX."""
    import torch
    from qwen_vl_utils import process_vision_info

    processor, model = _load_vlm()
    device = next(model.parameters()).device
    messages = [{"role": "user", "content": [{"type": "image", "image": image.convert("RGB")},
                                             {"type": "text", "text": prompt}]}]
    chat_text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(text=[chat_text], images=image_inputs, videos=video_inputs, padding=True, return_tensors="pt")
    inputs = inputs.to(device)
    try:
        with torch.no_grad():
            generated_ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        trimmed = [out[len(inp):] for inp, out in zip(inputs.input_ids, generated_ids)]
        return processor.batch_decode(trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
    finally:
        del inputs
        _release_vlm_memory()


GENERATORS = {"mlx": mlx_generate, "vlm": vlm_generate}


def _engine_model_name(engine):
    return {"mlx": MLX_MODEL_NAME, "vlm": VLM_MODEL_NAME}[engine]


def _clean(text):
    return re.sub(r"\s+", " ", str(text).strip().strip("\"'"))


def read_form_fields(image, form, passes, generate, page_path="", page_number=1):
    """FieldReads for the fields printed on this page of `form`, one
    reading per pass, combined by consensus.decide."""
    on_page = page_reader.page_fields(form, page_number)
    if not on_page:
        return []
    kinds = {key: page_reader.field_kind(key, kind) for _, key, kind in on_page}
    labels = {key: label for label, key, _ in on_page}
    per_pass = []
    for long_side in PASS_LONG_SIDES[:max(1, passes)]:
        try:
            values, _ = page_reader.read_form_page(image, form, generate, long_side=long_side,
                                                   page_number=page_number)
        except Exception as exc:
            values = {key: f"[error: {exc}]" for key in kinds}
        per_pass.append((long_side, values))

    returned = [key for key in kinds if any(key in values for _, values in per_pass)]
    reads = []
    for key in returned:
        if key in SKIP_HANDWRITTEN_KEYS:
            continue
        readings = [[f"page@{side}", "json", _clean(values[key]) if key in values else None]
                    for side, values in per_pass]
        decision = consensus.decide([r[2] for r in readings], field_kind=kinds[key])
        reads.append(FieldRead(key=key, label=labels[key], occurrence=1, value=decision.value,
                               status=decision.status, readings=readings, crop_path=str(page_path)))
    if form == "weekly" and page_number in (1, 2):
        try:
            checked = page_reader.read_checklists(image, generate)
        except Exception:
            checked = {}
        for key, options in checked.items():
            reads.append(FieldRead(key=key, label=key, occurrence=1, value="; ".join(options),
                                   status=consensus.AGREED, readings=[["page", "checklist", "; ".join(options)]],
                                   crop_path=str(page_path)))
    return reads


def _cache_key(file_path, engine, passes=1, form=None):
    stat = Path(file_path).stat()
    raw = (f"{file_path}:{stat.st_size}:{stat.st_mtime}:{engine}:{_engine_model_name(engine)}"
           f":page-{PAGE_READER_REVISION}:passes-{PASS_LONG_SIDES[:max(1, passes)]}:form-{form}")
    return hashlib.sha1(raw.encode()).hexdigest()[:16]


def _page_from_cache(p):
    reads = [FieldRead(**{**r, "bbox": tuple(r.get("bbox") or ())}) for r in p.get("field_reads", [])]
    days = p.get("log_days") or []
    return PageResult(page_number=p["page_number"], image_path=p["image_path"], page_kind=p.get("page_kind", ""),
                      field_reads=reads, log_days=days,
                      log_summary=exercise_log.summarize(days) if days else {},
                      log_status=p.get("log_status", ""))


def read_page(image, img_path, form, passes, generate, page_number=1):
    """One page: decide what it is and which way up, then read it whole."""
    if form and not page_reader.page_fields(form, page_number):
        return PageResult(page_number=page_number, image_path=str(img_path), page_kind="no questions")
    kind, turn = page_reader.classify_page(image, generate)
    if turn:
        # PIL turns counter-clockwise; a page whose text runs clockwise
        # ("right", 90) is turned back by the same amount.
        image = image.rotate(turn, expand=True)
    page = PageResult(page_number=0, image_path=str(img_path), page_kind=kind)
    if kind == "log":
        days, _ = page_reader.read_log_page(image, generate)
        page.log_days = days
        page.log_summary = exercise_log.summarize(days) if days else {}
        page.log_status = "read" if days else "table_not_located"
        return page
    # A CRF or exit file's form is known from where it was filed; the
    # classifier only decides between a weekly session form and a log.
    use_form = form or (kind if kind in page_reader.FORM_LABELS else None)
    if use_form:
        page.field_reads = read_form_fields(image, use_form, passes, generate, page_path=img_path,
                                            page_number=page_number)
    return page


def run_ocr_on_file(file_path, image_dir, ocr_cache_dir, use_vlm=True, force=False, engine="mlx", passes=2,
                    form=None):
    """PageResults for one form file. `form` is the form the file was filed
    as ("intake", "final", "exit"), or None for weekly files, which may be a
    session form or an Exercise Log page by page."""
    if engine not in HANDWRITING_ENGINES:
        raise ValueError(f"Unknown handwriting engine: {engine!r} (expected one of {HANDWRITING_ENGINES})")

    file_path = Path(file_path)
    ocr_cache_dir = Path(ocr_cache_dir)
    ocr_cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = ocr_cache_dir / f"{file_path.stem}.{_cache_key(file_path, engine, passes, form)}.json"

    if cache_path.exists() and not force:
        cached = json.loads(cache_path.read_text())
        pages = [_page_from_cache(p) for p in cached["pages"]]
        cached_revision = cached.get("log_revision", 1)
        # Revision 3 only added a second prompt for pages revision 2 read
        # nothing from; reading is greedy, so every other page would come
        # back the same.
        if cached_revision == 2:
            stale_pages = [p.log_status == "table_not_located" for p in pages]
        else:
            stale_pages = [p.page_kind == "log" for p in pages]
        if cached_revision == LOG_READER_REVISION or not any(stale_pages) or not use_vlm:
            return pages
        generate = GENERATORS[engine]
        for i, page in enumerate(pages):
            if stale_pages[i]:
                pages[i] = read_page(Image.open(page.image_path).convert("RGB"), page.image_path, form, passes,
                                     generate, page_number=page.page_number)
                pages[i].page_number = page.page_number
        _write_cache(cache_path, file_path, engine, pages)
        return pages

    image_paths = render_file_to_images(file_path, Path(image_dir) / file_path.stem)
    if not use_vlm:
        return [PageResult(page_number=i, image_path=str(p)) for i, p in enumerate(image_paths, start=1)]

    generate = GENERATORS[engine]
    pages = []
    for i, img_path in enumerate(image_paths, start=1):
        page = read_page(Image.open(img_path).convert("RGB"), img_path, form, passes, generate, page_number=i)
        page.page_number = i
        pages.append(page)
    _write_cache(cache_path, file_path, engine, pages)
    return pages


def _write_cache(cache_path, file_path, engine, pages):
    serializable = {
        "source": str(file_path),
        "engine": engine,
        "model": _engine_model_name(engine),
        "log_revision": LOG_READER_REVISION,
        "pages": [
            {
                "page_number": p.page_number,
                "image_path": p.image_path,
                "page_kind": p.page_kind,
                "field_reads": [r.__dict__ for r in p.field_reads],
                "log_days": p.log_days,
                "log_summary": p.log_summary,
                "log_status": p.log_status,
            }
            for p in pages
        ],
    }
    cache_path.write_text(json.dumps(serializable, indent=2))


def full_text(pages):
    return "\n".join(p.text for p in pages)
