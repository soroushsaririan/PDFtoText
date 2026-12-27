"""Per-participant and study summaries built from a run's CSVs."""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import progress_report as pr


class TestAsNumber:
    def test_plain_number_is_exact(self):
        assert pr.as_number("4") == (4.0, True)

    def test_the_readers_own_words_are_not_measurements(self):
        for word in ("Uncertain", "Not documented", "[illegible]", ""):
            assert pr.as_number(word) == (None, False)

    def test_a_unit_or_range_keeps_the_number_but_is_not_exact(self):
        # Participants write "41 miles" and "4-5" into number fields; a
        # strict parse would drop the week entirely.
        assert pr.as_number("41 miles") == (41.0, False)
        assert pr.as_number("4-5") == (4.0, False)
        assert pr.as_number("~10 miles") == (10.0, False)

    def test_words_with_no_number_read_as_nothing(self):
        assert pr.as_number("shin splints") == (None, False)


class TestAsYesno:
    def test_reads_both_answers(self):
        assert pr.as_yesno("Yes") == "Yes"
        assert pr.as_yesno("no") == "No"

    def test_an_unsettled_reading_is_neither(self):
        assert pr.as_yesno("Uncertain") is None
        assert pr.as_yesno("Not documented") is None


class TestColumn:
    def test_mean_is_over_what_was_read_not_over_the_weeks(self):
        frame = pd.DataFrame({"pain_now": ["2", "Uncertain", "4"]})
        col = pr.column(frame, "pain_now")
        assert col.n == 2 and col.mean == 3.0 and col.missing == 1

    def test_change_runs_first_read_to_last_read(self):
        frame = pd.DataFrame({"pain_now": ["5", "Not documented", "1"]})
        col = pr.column(frame, "pain_now")
        assert col.first == 5.0 and col.last == 1.0 and col.change == -4.0

    def test_a_single_reading_has_no_change(self):
        assert pr.column(pd.DataFrame({"p": ["3"]}), "p").change is None

    def test_a_column_the_run_never_wrote_is_empty_not_an_error(self):
        col = pr.column(pd.DataFrame({"other": [1]}), "mileage")
        assert col.n == 0 and col.mean is None


class TestFormatting:
    def test_counts_print_without_a_decimal_tail(self):
        assert pr._num(4.0) == "4"
        assert pr._num(10.75) == "10.8"

    def test_nothing_read_prints_as_a_dash(self):
        assert pr._num(None) == "-"
        assert pr._signed(None) == "-"

    def test_no_change_carries_no_sign(self):
        # "+0" reads as an improvement; it isn't one.
        assert pr._signed(0.0) == "0"

    def test_a_change_keeps_its_direction(self):
        assert pr._signed(-4.0) == "-4"
        assert pr._signed(1.5) == "+1.5"


def write_run(tmp_path, weekly, visits=None, review=None, unread=None):
    pd.DataFrame(weekly).to_csv(tmp_path / "summary.csv", index=False)
    for name, rows in (("visits.csv", visits), ("review_queue.csv", review),
                       ("unread_logs.csv", unread)):
        if rows:
            pd.DataFrame(rows).to_csv(tmp_path / name, index=False)
    return tmp_path


WEEKLY = [
    {"participant_id": "VPT001", "week": 1, "status": "completed",
     "days_exercised": "4", "mileage": "10", "pain_usual": "5"},
    {"participant_id": "VPT001", "week": 2, "status": "completed",
     "days_exercised": "6", "mileage": "12", "pain_usual": "2"},
    {"participant_id": "VPT001", "week": 3, "status": "missed"},
]


class TestParticipantMetrics:
    def test_counts_separate_completed_from_missed(self, tmp_path):
        data = pr.load(write_run(tmp_path, WEEKLY))
        row = pr.participant_metrics("VPT001", data)
        assert row["weeks_recorded"] == 3
        assert row["weeks_completed"] == 2
        assert row["weeks_missed"] == 1

    def test_a_missed_week_is_left_out_of_the_means(self, tmp_path):
        data = pr.load(write_run(tmp_path, WEEKLY))
        row = pr.participant_metrics("VPT001", data)
        assert row["days_exercised_mean"] == 5.0 and row["days_exercised_n"] == 2

    def test_weekly_pain_change_runs_across_the_weeks(self, tmp_path):
        data = pr.load(write_run(tmp_path, WEEKLY))
        row = pr.participant_metrics("VPT001", data)
        assert row["pain_usual_change"] == -3.0

    def test_intake_to_final_comes_from_the_visits(self, tmp_path):
        visits = [
            {"participant_id": "VPT001", "visit_type": "intake", "pain_usual": "7", "age": "20"},
            {"participant_id": "VPT001", "visit_type": "final", "pain_usual": "3"},
        ]
        data = pr.load(write_run(tmp_path, WEEKLY, visits=visits))
        row = pr.participant_metrics("VPT001", data)
        assert row["pain_usual_intake"] == 7.0
        assert row["pain_usual_final"] == 3.0
        assert row["pain_usual_intake_to_final"] == -4.0
        assert row["has_intake"] and row["has_final"]

    def test_without_visits_the_before_after_is_blank_not_zero(self, tmp_path):
        data = pr.load(write_run(tmp_path, WEEKLY))
        row = pr.participant_metrics("VPT001", data)
        assert row["pain_usual_intake_to_final"] is None
        assert not row["has_intake"]


class TestRendering:
    def test_a_missing_visits_file_is_not_reported_as_a_missing_visit(self, tmp_path):
        # The two say different things: one is a gap in the study's records,
        # the other is a pipeline step that has not been run.
        data = pr.load(write_run(tmp_path, WEEKLY))
        text = pr.render_participant("VPT001", pr.participant_metrics("VPT001", data), data)
        assert "visits.csv has not been written yet" in text
        assert "No intake" not in text

    def test_a_participant_with_no_final_visit_is_named_as_such(self, tmp_path):
        visits = [{"participant_id": "VPT001", "visit_type": "intake", "pain_usual": "7"}]
        data = pr.load(write_run(tmp_path, WEEKLY, visits=visits))
        text = pr.render_participant("VPT001", pr.participant_metrics("VPT001", data), data)
        assert "No final visit on file" in text

    def test_study_report_states_coverage_per_field(self, tmp_path):
        data = pr.load(write_run(tmp_path, WEEKLY))
        frame = pd.DataFrame([pr.participant_metrics("VPT001", data)])
        text = pr.render_study(frame, data)
        assert "## Data coverage" in text
        assert "## Outcomes" in text

    def test_review_backlog_is_surfaced_to_the_reader(self, tmp_path):
        review = [{"participant_id": "VPT001", "field": "mileage"},
                  {"participant_id": "VPT001", "field": "pain_now"}]
        data = pr.load(write_run(tmp_path, WEEKLY, review=review))
        row = pr.participant_metrics("VPT001", data)
        assert row["fields_flagged"] == 2
        assert "2 field(s) are in review_queue.csv" in pr.render_participant("VPT001", row, data)


def test_a_log_week_counts_as_unread_only_when_no_page_gave_a_row(tmp_path):
    run = write_run(tmp_path, WEEKLY, unread=[
        {"participant_id": "VPT001", "week": 1, "source": "log1.pdf", "page": "p1.png"},
        {"participant_id": "VPT001", "week": 2, "source": "log2.pdf", "page": "p1.png"},
        {"participant_id": "VPT001", "week": 2, "source": "log2.pdf", "page": "p3.png"},
    ])
    pd.DataFrame([{"participant_id": "VPT001", "week": 1, "day": 1, "completed": "Y"}]).to_csv(
        run / "exercise_log_days.csv", index=False)
    data = pr.load(run)
    assert pr.participant_metrics("VPT001", data)["weeks_log_unread"] == 1
