import json
"""Typing in the fields the reader could not settle on."""

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import review_entry as re_
import run_analysis as run


QUEUE = [
    {"participant_id": "VPT001", "source": "a.pdf", "form": "CRF visit 3", "week": "",
     "field": "pain_worst", "label": "WORST pain?", "value": "Uncertain",
     "status": "illegible", "readings": "ink: [illegible]; raised: [illegible]", "crop": "a.png"},
    {"participant_id": "VPT001", "source": "b.pdf", "form": "weekly", "week": 2,
     "field": "mileage", "label": "Mileage?", "value": "15",
     "status": "review", "readings": "ink: 15; raised: 16", "crop": "b.png"},
]


@pytest.fixture
def out_dir(tmp_path):
    pd.DataFrame(QUEUE).to_csv(tmp_path / "review_queue.csv", index=False)
    return tmp_path


class TestWeekKey:
    def test_the_same_week_keys_the_same_however_it_was_written(self):
        assert re_.week_key(2) == re_.week_key("2") == re_.week_key(2.0) == "2"

    def test_a_visit_with_no_week_keys_as_empty(self):
        assert re_.week_key(None) == "" and re_.week_key("") == ""


class TestPending:
    def test_offers_every_flagged_field(self, out_dir):
        assert len(re_.pending(out_dir)) == 2

    def test_fields_with_no_value_at_all_come_first(self, out_dir):
        # A "review" row already carries a best guess; an "illegible" one
        # carries nothing, so it is the one worth a person's time.
        assert re_.pending(out_dir)[0]["status"] == "illegible"

    def test_what_was_typed_already_is_not_asked_again(self, out_dir):
        csv = out_dir / "in.csv"
        csv.write_text("key,value\n\"VPT001|CRF visit 3||pain_worst\",4\n")
        re_.apply_csv(csv, out_dir)
        left = re_.pending(out_dir)
        assert len(left) == 1 and left[0]["field"] == "mileage"


class TestApply:
    def test_writes_a_file_run_analysis_can_read(self, out_dir):
        csv = out_dir / "in.csv"
        csv.write_text("key,value\n\"VPT001|weekly|2|mileage\",16\n")
        written, total, path = re_.apply_csv(csv, out_dir)
        assert (written, total) == (1, 1)
        assert list(pd.read_csv(path).columns) == ["participant_id", "form", "week", "field", "value"]

    def test_a_second_pass_keeps_the_first(self, out_dir):
        for key, value in (("VPT001|weekly|2|mileage", "16"),
                           ("VPT001|CRF visit 3||pain_worst", "4")):
            csv = out_dir / "in.csv"
            csv.write_text(f'key,value\n"{key}",{value}\n')
            re_.apply_csv(csv, out_dir)
        assert len(pd.read_csv(out_dir / re_.RESOLVED_NAME)) == 2

    def test_a_blank_answer_is_skipped_not_stored_as_empty(self, out_dir):
        csv = out_dir / "in.csv"
        csv.write_text('key,value\n"VPT001|weekly|2|mileage",\n')
        written, total, _ = re_.apply_csv(csv, out_dir)
        assert (written, total) == (0, 0)


def result(**over):
    base = {
        "participant_id": "VPT001",
        "weeks": [{"week": 2, "status": "completed", "fields": {"mileage": "15"}}],
        "intake": None,
        "final": {"visit": 3, "file": "a.pdf", "fields": {"pain_worst": "Uncertain"}},
        "intermediate_visits": [],
        "exit": None,
        "review": [{"form": "CRF visit 3", "week": None, "field": "pain_worst"},
                   {"form": "weekly", "week": 2, "field": "mileage"}],
    }
    base.update(over)
    return base


class TestApplyResolved:
    def test_a_typed_value_replaces_what_the_model_read(self):
        res = result()
        run.apply_resolved(res, {("VPT001", "CRF visit 3", "", "pain_worst"): "4"})
        assert res["final"]["fields"]["pain_worst"] == "4"

    def test_it_reaches_weekly_fields_too(self):
        res = result()
        run.apply_resolved(res, {("VPT001", "weekly", "2", "mileage"): "16"})
        assert res["weeks"][0]["fields"]["mileage"] == "16"

    def test_a_field_someone_typed_leaves_the_review_queue(self):
        res = result()
        run.apply_resolved(res, {("VPT001", "CRF visit 3", "", "pain_worst"): "4"})
        assert [r["field"] for r in res["review"]] == ["mileage"]

    def test_another_participants_value_is_left_alone(self):
        res = result()
        used = run.apply_resolved(res, {("VPT099", "weekly", "2", "mileage"): "99"})
        assert used == 0 and res["weeks"][0]["fields"]["mileage"] == "15"

    def test_nothing_resolved_changes_nothing(self):
        res = result()
        assert run.apply_resolved(res, {}) == 0
        assert len(res["review"]) == 2


class TestReportedValue:
    def test_keep_offers_the_weekly_total_not_the_day_it_was_flagged_on(self, out_dir):
        # review_queue's value for a log-derived field names the day the
        # total was questioned; keeping that would replace the week's sum
        # with a note about one of its parts.
        pd.DataFrame([{"participant_id": "VPT001", "week": 2, "status": "completed",
                       "mileage": "35.28"}]).to_csv(out_dir / "summary.csv", index=False)
        pd.DataFrame([dict(QUEUE[1], value="day 6: 31.08 miles",
                           status="implausible")]).to_csv(out_dir / "review_queue.csv", index=False)
        item = re_.pending(out_dir)[0]
        assert item["reported"] == "35.28"
        assert item["flagged"] == "day 6: 31.08 miles"

    def test_a_visit_field_is_found_too(self, out_dir):
        pd.DataFrame([{"participant_id": "VPT001", "visit_type": "final", "visit": 3,
                       "source": "a.pdf", "pain_worst": "4",
                       "needs_review": ""}]).to_csv(out_dir / "visits.csv", index=False)
        item = [i for i in re_.pending(out_dir) if i["field"] == "pain_worst"][0]
        assert item["reported"] == "4"

    def test_a_field_with_nothing_reported_offers_nothing_to_keep(self, out_dir):
        assert re_.pending(out_dir)[0]["reported"] == ""


class TestFormOf:
    @pytest.mark.parametrize("stem,want", [
        ("VPT004 CRF visit 1", ("VPT004", "CRF visit 1", "")),
        ("VPT020 week3 VPT session", ("VPT020", "weekly", "3")),
        ("VPT002 Week3 VPT session", ("VPT002", "weekly", "3")),
        ("VPT012 Weekly Visit 4", ("VPT012", "weekly", "4")),
        ("VPT019 weekly session 1", ("VPT019", "weekly", "1")),
        ("VPT 012 Weekly Visit 1", ("VPT012", "weekly", "1")),
        ("VPT007 exit survey", ("VPT007", "exit survey", "")),
    ])
    def test_the_naming_styles_the_study_actually_uses(self, stem, want):
        assert re_.form_of(stem) == want

    def test_a_crf_number_is_not_read_as_a_week(self):
        # "CRF visit 2" holds a 2 that is a visit, not a week; a weekly key
        # built from it would point at somebody's week 2 form.
        assert re_.form_of("VPT001 CRF visit 2")[1] == "CRF visit 2"

    def test_no_participant_number_is_refused(self):
        assert re_.form_of("VPT CRF visit 1 repeat") is None


class TestSweep:
    def _run(self, tmp_path, dirs, summary=None, visits=None, resolved=None):
        cache = tmp_path / "ocr_cache"
        cache.mkdir()
        for n, (stem, fields) in enumerate(dirs.items()):
            page = tmp_path / "rendered_pages" / stem / "page_03.png"
            reads = [{"key": f, "crop_path": str(page)} for f in fields]
            (cache / f"{n}.json").write_text(json.dumps(
                {"source": f"/usb/{stem}.pdf", "pages": [{"field_reads": reads}]}))
        if summary is not None:
            pd.DataFrame(summary).to_csv(tmp_path / "summary.csv", index=False)
        if visits is not None:
            pd.DataFrame(visits).to_csv(tmp_path / "visits.csv", index=False)
        if resolved is not None:
            pd.DataFrame(resolved).to_csv(tmp_path / "review_resolved.csv", index=False)
        return re_.sweep(tmp_path, re_.FIELD_GROUPS["pain"])

    def test_a_crop_the_csvs_do_not_confirm_is_set_aside(self, tmp_path):
        # Reading week 9 out of a file name the run filed as week 1 would put
        # this crop beside a number it does not belong to.
        items, unmatched = self._run(
            tmp_path, {"VPT001 week9 VPT session": ["pain_now"]},
            summary=[{"participant_id": "VPT001", "week": 1, "pain_now": 3}])
        assert items == [] and unmatched == 1

    def test_a_confirmed_crop_is_offered_with_its_reported_value(self, tmp_path):
        items, unmatched = self._run(
            tmp_path, {"VPT001 week1 VPT session": ["pain_now"]},
            summary=[{"participant_id": "VPT001", "week": 1, "pain_now": 3}])
        assert unmatched == 0 and len(items) == 1
        assert items[0]["reported"] == "3"
        assert items[0]["key"] == "VPT001|weekly|1|pain_now"
        assert items[0]["prefill"] is True

    def test_fields_already_typed_by_hand_are_not_asked_again(self, tmp_path):
        items, _ = self._run(
            tmp_path, {"VPT001 week1 VPT session": ["pain_now", "pain_worst"]},
            summary=[{"participant_id": "VPT001", "week": 1, "pain_now": 3, "pain_worst": 5}],
            resolved=[{"participant_id": "VPT001", "form": "weekly", "week": 1,
                       "field": "pain_now", "value": "0"}])
        assert [i["field"] for i in items] == ["pain_worst"]

    def test_only_the_asked_for_fields_come_back(self, tmp_path):
        items, _ = self._run(
            tmp_path, {"VPT001 week1 VPT session": ["pain_now", "mileage"]},
            summary=[{"participant_id": "VPT001", "week": 1, "pain_now": 3, "mileage": 12}])
        assert [i["field"] for i in items] == ["pain_now"]

    def test_weeks_run_in_number_order_not_text_order(self, tmp_path):
        items, _ = self._run(
            tmp_path,
            {f"VPT001 week{w} VPT session": ["pain_now"] for w in (1, 2, 10)},
            summary=[{"participant_id": "VPT001", "week": w, "pain_now": 1}
                     for w in (1, 2, 10)])
        assert [i["week"] for i in items] == ["1", "2", "10"]
