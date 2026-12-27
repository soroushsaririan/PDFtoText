import fitz
import pytest
from PIL import Image, ImageDraw

import ocr_pipeline as ocr


class TestReleaseVlmMemory:
    def test_runs_without_error_regardless_of_device(self):
        # No MPS/CUDA on the test machine is a valid case too -- this must
        # never raise, since vlm_generate() calls it after every page read.
        ocr._release_vlm_memory()


class TestLooksLikePdf:
    def test_a_real_pdf_is_recognized(self, tmp_path):
        p = tmp_path / "form.pdf"
        p.write_bytes(b"%PDF-1.7\nrest of the file")
        assert ocr.looks_like_pdf(p) is True

    def test_a_jpeg_renamed_to_pdf_is_not(self, tmp_path):
        p = tmp_path / "form.pdf"
        p.write_bytes(b"\xff\xd8\xff\xe0\x00\x10JFIF")
        assert ocr.looks_like_pdf(p) is False

    def test_a_missing_file_is_not(self, tmp_path):
        assert ocr.looks_like_pdf(tmp_path / "nope.pdf") is False


class TestRenderFileToImages:
    """Form files are dispatched on their actual format: study staff hand us
    phone photos copy-renamed to ".pdf"."""

    def test_a_jpeg_renamed_to_pdf_is_rendered_as_an_image(self, tmp_path):
        src = tmp_path / "Exercise Log week 1 .pdf"
        Image.new("RGB", (120, 80), "white").save(src, format="JPEG")

        got = ocr.render_file_to_images(src, tmp_path / "out")

        assert [p.name for p in got] == ["page_01.png"]
        assert Image.open(got[0]).size == (120, 80)

    def test_a_heic_renamed_to_pdf_is_rendered_as_an_image(self, tmp_path):
        src = tmp_path / "Exercise Log week 3 .pdf"
        Image.new("RGB", (64, 48), "white").save(src, format="HEIF")

        got = ocr.render_file_to_images(src, tmp_path / "out")

        assert Image.open(got[0]).size == (64, 48)

    def test_an_unreadable_file_raises_unreadable_file(self, tmp_path):
        src = tmp_path / "truncated.pdf"
        src.write_bytes(b"%PDF-1.4\nnot really a pdf at all")

        with pytest.raises(ocr.UnreadableFile) as caught:
            ocr.render_file_to_images(src, tmp_path / "out")

        assert "truncated.pdf" in str(caught.value)

    def test_a_real_pdf_still_goes_through_the_pdf_renderer(self, tmp_path):
        src = tmp_path / "form.pdf"
        doc = fitz.open()
        doc.new_page()
        doc.new_page()
        doc.save(str(src))
        doc.close()

        got = ocr.render_file_to_images(src, tmp_path / "out")

        assert [p.name for p in got] == ["page_01.png", "page_02.png"]


def scripted(*replies):
    """A generate() that hands back replies in order and records each call."""
    calls = []

    def generate(image, prompt, max_new_tokens):
        calls.append((image.size, prompt))
        return replies[len(calls) - 1]

    generate.calls = calls
    return generate


class TestReadPage:
    def test_a_weekly_form_is_read_once_per_pass_and_voted(self):
        gen = scripted("WEEKLY UPRIGHT",
                       '{"days_ran": "3", "pain_now": "0", "too_difficult": "No"}',
                       '{"days_ran": "3", "pain_now": "1", "too_difficult": "No"}',
                       '{"exercise_types": ["Hip Strength"], "cues_list": []}')
        page = ocr.read_page(Image.new("RGB", (2400, 3000), "white"), "p.png", None, 2, gen)
        reads = {r.key: r for r in page.field_reads}
        assert reads["days_ran"].value == "3" and reads["days_ran"].status == "agreed"
        assert reads["pain_now"].status == "review"
        assert reads["too_difficult"].value == "No"
        assert reads["exercise_types"].value == "Hip Strength"
        first, second = (size for size, _ in gen.calls[1:3])
        assert max(first) == ocr.PASS_LONG_SIDES[0] and max(second) == ocr.PASS_LONG_SIDES[1]

    def test_the_filed_form_wins_over_the_classifier(self):
        gen = scripted("WEEKLY UPRIGHT", '{"age": "34"}', '{"age": "34"}')
        page = ocr.read_page(Image.new("RGB", (800, 1000), "white"), "p.png", "intake", 2, gen)
        assert [r.key for r in page.field_reads] == ["age"]
        assert "Age (yrs):" in gen.calls[1][1]

    def test_a_sideways_log_is_turned_before_it_is_read(self):
        gen = scripted("LOG RIGHT", '[{"day": 1, "completed": "CHECK", "exercise_count": "6", "running": "3 mi"}]')
        page = ocr.read_page(Image.new("RGB", (3000, 2000), "white"), "p.png", None, 2, gen)
        assert page.log_status == "read"
        assert page.log_summary["days_exercised"] == 1
        width, height = gen.calls[1][0]
        assert height > width

    def test_a_log_with_no_rows_returned_is_left_for_a_person(self):
        gen = scripted("LOG UPRIGHT", "I cannot read this table.", "[]")
        page = ocr.read_page(Image.new("RGB", (800, 1000), "white"), "p.png", None, 2, gen)
        assert page.log_status == "table_not_located"

    def test_half_a_table_turned_away_is_asked_for_again(self):
        gen = scripted("LOG UPRIGHT", "[]",
                       '[{"day": 5, "completed": "Yes", "exercise_count": "5", "running": "6 mile run"}]')
        page = ocr.read_page(Image.new("RGB", (800, 1000), "white"), "p.png", None, 2, gen)
        assert page.log_status == "read"
        assert [d["day"] for d in page.log_days] == [5]

    def test_participant_id_is_never_kept_from_handwriting(self):
        gen = scripted("EXIT UPRIGHT", '{"participant_id": "VPT099", "satisfaction": "good"}')
        page = ocr.read_page(Image.new("RGB", (800, 1000), "white"), "p.png", "exit", 1, gen)
        assert [r.key for r in page.field_reads] == ["satisfaction"]

    def test_a_failing_model_call_is_recorded_not_raised(self):
        def broken(image, prompt, max_new_tokens):
            if "What is this page" in prompt:
                return "FINAL UPRIGHT"
            raise RuntimeError("out of memory")

        page = ocr.read_page(Image.new("RGB", (800, 1000), "white"), "p.png", "final", 1, broken)
        assert page.field_reads
        assert all(r.status == "illegible" for r in page.field_reads)

    def test_a_crf_page_with_no_questions_is_not_sent_to_the_model(self):
        gen = scripted()
        page = ocr.read_page(Image.new("RGB", (800, 1000), "white"), "p.png", "intake", 1, gen, page_number=2)
        assert page.field_reads == [] and gen.calls == []

    def test_a_page_is_asked_only_its_own_questions(self):
        gen = scripted("INTAKE UPRIGHT", '{"age": "34", "pain_now": "2"}')
        page = ocr.read_page(Image.new("RGB", (800, 1000), "white"), "p.png", "intake", 1, gen, page_number=1)
        assert [r.key for r in page.field_reads] == ["age"]
        assert "pain" not in gen.calls[1][1].lower()


class TestLogRevision:
    """A change to log reading re-reads only the log pages of a cached file."""

    def _file(self, tmp_path):
        pdf = tmp_path / "VPT099 Exercise Log Week 1.pdf"
        doc = fitz.open()
        doc.new_page(width=300, height=200)
        doc.new_page(width=300, height=200)
        doc.save(pdf)
        return pdf

    def test_only_log_pages_are_read_again(self, tmp_path, monkeypatch):
        pdf = self._file(tmp_path)
        first = scripted("WEEKLY UPRIGHT", '{"days_ran": "3"}', '{}',
                         "LOG UPRIGHT", '[{"day": 1, "completed": "X"}]')
        monkeypatch.setitem(ocr.GENERATORS, "mlx", first)
        ocr.run_ocr_on_file(pdf, tmp_path / "img", tmp_path / "cache", passes=1)
        monkeypatch.setattr(ocr, "LOG_READER_REVISION", ocr.LOG_READER_REVISION + 1)
        again = scripted("LOG UPRIGHT", '[{"day": 1, "completed": "Y"}]')
        monkeypatch.setitem(ocr.GENERATORS, "mlx", again)
        pages = ocr.run_ocr_on_file(pdf, tmp_path / "img", tmp_path / "cache", passes=1)
        assert len(again.calls) == 2
        assert pages[0].field_reads[0].value == "3"
        assert pages[1].log_summary["days_exercised"] == 1
        # and the rewritten cache is current: a third load reads nothing
        none = scripted()
        monkeypatch.setitem(ocr.GENERATORS, "mlx", none)
        ocr.run_ocr_on_file(pdf, tmp_path / "img", tmp_path / "cache", passes=1)
        assert none.calls == []
