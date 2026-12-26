"""Score the whole-page reader against the hand-checked sample.

    ./.venv/bin/python benchmark/score_page_reader.py --data-dir "<VPT files folder>"
    ./.venv/bin/python benchmark/accuracy_report.py --scored benchmark/real_ground_truth_sample_scored_page.xlsx

Each hand-checked page is rendered from its source file and shown to the
model whole, once, with no crop and no OCR text; every ground-truth field
on that page is then scored from the single reply. A field the model left
out of its reply is scored as "[not returned]", which counts as wrong.

Progress is written after every page, so an interrupted run picks up where
it stopped.
"""
import argparse
import sys
import tempfile
import time
from pathlib import Path

import pandas as pd
from PIL import Image

BENCH_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BENCH_DIR.parent / "src"))

import ocr_pipeline as op  # noqa: E402
import page_reader as pr  # noqa: E402

GT_PATH = BENCH_DIR / "real_ground_truth_sample.xlsx"
OUT_PATH = BENCH_DIR / "real_ground_truth_sample_scored_page.xlsx"
NOT_RETURNED = "[not returned]"


def find_source(data_dir, participant, name):
    hits = sorted((Path(data_dir) / participant).rglob(name))
    return hits[0] if hits else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out", default=str(OUT_PATH))
    ap.add_argument("--kind", help="only pages holding at least one field of this kind, e.g. yesno")
    args = ap.parse_args()

    gt = pd.read_excel(GT_PATH)
    out_path = Path(args.out)
    done = pd.read_excel(out_path) if out_path.exists() else None
    finished = set()
    if done is not None:
        finished = {(r.pdf, int(r.page)) for r in done.itertuples() if isinstance(r.page_reply, str)}
        gt = done

    if "page_reply" not in gt:
        gt["page_reply"] = None
    gt["result"] = gt["result"].astype(object)
    gt["page_reply"] = gt["page_reply"].astype(object)

    groups = list(gt.groupby(["participant", "pdf", "page", "form_type"], sort=False))
    if args.kind:
        groups = [(k, rows) for k, rows in groups if (rows.field_kind == args.kind).any()]
    render_root = Path(tempfile.mkdtemp(prefix="page_reader_"))
    for n, ((participant, pdf, page, form), rows) in enumerate(groups, 1):
        if (pdf, int(page)) in finished:
            continue
        source = find_source(args.data_dir, participant, pdf)
        if source is None:
            print(f"[{n}/{len(groups)}] missing source: {participant}/{pdf}", flush=True)
            continue
        images = op.render_file_to_images(source, render_root / f"{participant}_{source.stem}")
        image = Image.open(images[int(page) - 1]).convert("RGB")
        start = time.time()
        values, reply = pr.read_form_page(image, form, op.mlx_generate, page_number=int(page))
        for idx in rows.index:
            gt.at[idx, "result"] = values.get(gt.at[idx, "field_key"], NOT_RETURNED)
            gt.at[idx, "page_reply"] = reply
        gt.to_excel(out_path, index=False)
        print(f"[{n}/{len(groups)}] {pdf} p{page}: {time.time() - start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
