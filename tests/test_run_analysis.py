"""The CSVs a run writes out, built from an analyze_participant result."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import run_analysis as run


def result(**over):
    base = {
        "participant_id": "VPT013",
        "weeks": [],
        "review": [],
        "unread_logs": [],
    }
    base.update(over)
    return base


class TestLogRows:
    def test_one_row_per_day_read(self):
        weeks = [{"week": 2, "status": "completed", "log_days": [
            {"source_page": "p/page_01.png", "day": 1, "completed": "CHECK", "running": None},
            {"source_page": "p/page_01.png", "day": 2, "completed": None, "running": "3 miles"},
        ]}]
        rows = run.build_log_rows(result(weeks=weeks))
        assert [r["day"] for r in rows] == [1, 2]
        assert rows[0]["participant_id"] == "VPT013" and rows[0]["week"] == 2
        assert rows[1]["running"] == "3 miles"

    def test_a_week_with_no_log_contributes_nothing(self):
        weeks = [{"week": 1, "status": "completed", "log_days": []},
                 {"week": 3, "status": "missed"}]
        assert run.build_log_rows(result(weeks=weeks)) == []


class TestWeeklyRows:
    def test_a_missed_week_still_gets_a_row(self):
        weeks = [{"week": 4, "status": "missed", "fields": None}]
        rows = run.build_weekly_rows(result(weeks=weeks))
        assert len(rows) == 1 and rows[0]["status"] == "missed"
        assert "mileage" not in rows[0]

    def test_flagged_fields_are_named_on_their_week(self):
        weeks = [{"week": 2, "status": "completed",
                  "fields": {"participant_id": "VPT013", "mileage": "35.28"}}]
        review = [{"form": "weekly", "week": 2, "field": "mileage"},
                  {"form": "weekly", "week": 3, "field": "pain_now"},
                  {"form": "CRF visit 1", "week": None, "field": "age"}]
        rows = run.build_weekly_rows(result(weeks=weeks, review=review))
        assert rows[0]["needs_review"] == "mileage"
        # participant_id comes from the folder name, not the handwriting
        assert "participant_id" not in rows[0] or rows[0]["participant_id"] == "VPT013"


class TestWeekColumn:
    """One blank week from a CRF row turned the whole column into
    "2.0", so filtering the review queue by week matched nothing."""

    def test_a_week_number_stays_a_whole_number(self):
        assert run._week_text(2) == "2"

    def test_a_row_with_no_week_is_blank(self):
        assert run._week_text(None) == ""


class TestWriteOrClear:
    def test_rows_are_written(self, tmp_path):
        path = tmp_path / "q.csv"
        run.write_or_clear([{"a": 1}], path)
        assert path.exists()

    def test_an_emptied_list_removes_last_runs_file(self, tmp_path):
        # Everything flagged has since been checked; leaving the old file
        # behind would keep reporting work that is done.
        path = tmp_path / "q.csv"
        run.write_or_clear([{"a": 1}], path)
        run.write_or_clear([], path)
        assert not path.exists()

    def test_no_rows_and_no_file_is_not_an_error(self, tmp_path):
        assert run.write_or_clear([], tmp_path / "never.csv") == 0
