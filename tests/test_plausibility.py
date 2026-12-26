import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import plausibility
import run_analysis as run


class TestOutOfRange:
    def test_a_merged_mileage_is_caught(self):
        number, cap, _why = plausibility.out_of_range("mileage", "147")
        assert (number, cap) == (147.0, 60)

    def test_a_real_mileage_is_left_alone(self):
        assert plausibility.out_of_range("mileage", "18") is None

    def test_the_cap_itself_is_allowed(self):
        assert plausibility.out_of_range("days_ran", "7") is None

    def test_a_pain_score_past_the_scale_is_caught(self):
        assert plausibility.out_of_range("pain_worst", "12") is not None

    def test_a_field_with_no_range_is_never_flagged(self):
        assert plausibility.out_of_range("injury_location", "999") is None

    def test_written_units_are_a_transcription_question_not_a_range_one(self):
        # "28k" and "5 (3 sets)" are somebody writing in their own units;
        # whoever typed them has already seen the page.
        assert plausibility.out_of_range("mileage", "28k") is None
        assert plausibility.out_of_range("exercises_per_session", "5 (3 sets)") is None

    def test_a_range_answer_is_not_a_number(self):
        assert plausibility.out_of_range("distance_per_week", "0-5") is None

    def test_an_unread_field_is_not_a_number(self):
        for text in ("", "Uncertain", "[illegible]", "[blank]", None):
            assert plausibility.out_of_range("mileage", text) is None

    def test_a_decimal_is_read_as_written(self):
        assert plausibility.out_of_range("mileage", "11.5") is None
        assert plausibility.out_of_range("mileage", "111.5") is not None


class TestCheck:
    def test_reports_the_field_and_why(self):
        found = dict(plausibility.check({"mileage": "147", "days_ran": "3"}))
        assert list(found) == ["mileage"]
        assert "147" in found["mileage"] and "60" in found["mileage"]

    def test_a_whole_number_is_not_written_with_a_decimal_point(self):
        detail = dict(plausibility.check({"mileage": "147"}))["mileage"]
        assert detail.startswith("147 is past")


def result(fields=None, review=None):
    return {
        "participant_id": "VPT001",
        "weeks": [{"week": 2, "status": "completed", "files": [],
                   "fields": fields if fields is not None else {"mileage": "147"}}],
        "intake": None, "final": None, "exit": None, "intermediate_visits": [],
        "review": review if review is not None else [],
    }


class TestQueueImplausible:
    def test_a_merged_number_reaches_the_queue(self):
        res = result()
        assert run.queue_implausible(res, {}) == 1
        entry = res["review"][0]
        assert (entry["field"], entry["status"], entry["week"]) == ("mileage", "implausible", 2)

    def test_a_value_somebody_typed_is_left_alone(self):
        # They saw the page; the pipeline does not get to argue with them.
        res = result()
        assert run.queue_implausible(res, {("VPT001", "weekly", "2", "mileage"): "147"}) == 0
        assert res["review"] == []

    def test_a_field_already_queued_is_not_queued_twice(self):
        res = result(review=[{"form": "weekly", "week": 2, "field": "mileage", "status": "review"}])
        assert run.queue_implausible(res, {}) == 0
        assert len(res["review"]) == 1

    def test_a_skipped_week_is_not_scanned(self):
        res = result()
        res["weeks"][0]["status"] = "missing"
        assert run.queue_implausible(res, {}) == 0

    def test_visit_fields_are_scanned_too(self):
        res = result(fields={})
        res["intake"] = {"visit": 1, "file": "VPT001 CRF visit 1.pdf",
                         "fields": {"exercises_per_session": "15"}}
        assert run.queue_implausible(res, {}) == 1
        assert res["review"][0]["form"] == "CRF visit 1"

    def test_a_clean_form_adds_nothing(self):
        assert run.queue_implausible(result(fields={"mileage": "18", "pain_now": "3"}), {}) == 0


class TestPace:
    def test_a_four_minute_marathon_is_caught(self):
        assert plausibility.pace_disagrees(
            {"running_minutes": "4", "distance_per_week": "25"}) is not None

    def test_an_ordinary_week_passes(self):
        assert plausibility.pace_disagrees(
            {"running_minutes": "330", "distance_per_week": "35"}) is None

    def test_a_slow_but_real_runner_passes(self):
        assert plausibility.pace_disagrees(
            {"running_minutes": "160", "distance_per_week": "12"}) is None

    def test_impossibly_slow_is_caught_too(self):
        assert plausibility.pace_disagrees(
            {"running_minutes": "600", "distance_per_week": "2"}) is not None

    def test_one_field_alone_says_nothing(self):
        assert plausibility.pace_disagrees({"running_minutes": "4"}) is None

    def test_a_range_answer_is_left_to_the_person_who_typed_it(self):
        assert plausibility.pace_disagrees(
            {"running_minutes": "4", "distance_per_week": "20-25"}) is None

    def test_zero_miles_is_not_a_division_error(self):
        assert plausibility.pace_disagrees(
            {"running_minutes": "30", "distance_per_week": "0"}) is None

    def test_check_reports_it_against_the_minutes_field(self):
        found = dict(plausibility.check(
            {"running_minutes": "4", "distance_per_week": "25"}))
        assert "min/mile" in found["running_minutes"]
