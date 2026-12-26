import sys
from pathlib import Path

import pandas as pd
import pytest

BENCH = Path(__file__).resolve().parents[1] / "benchmark"
sys.path.insert(0, str(BENCH))

import accuracy_report as ar  # noqa: E402


class TestNormalize:
    @pytest.mark.parametrize("raw,want", [
        ("  4 ", "4"),
        ("4.0", "4"),
        ('"Yes"', "yes"),
        ("[blank]", "<blank>"),
        ("(illegible)", "<illegible>"),
        ("achilles  tendon", "achilles tendon"),
    ])
    def test_forms_that_mean_the_same_thing_compare_equal(self, raw, want):
        assert ar.normalize(raw) == want


class TestWilson:
    def test_no_rows_is_not_a_division_error(self):
        assert ar.wilson(0, 0) == (0.0, 0.0)

    def test_interval_brackets_the_rate(self):
        lo, hi = ar.wilson(30, 40)
        assert lo < 75 < hi

    def test_seven_rows_are_reported_as_less_certain_than_seventy(self):
        narrow = ar.wilson(50, 70)
        wide = ar.wilson(5, 7)
        assert (wide[1] - wide[0]) > (narrow[1] - narrow[0])

    def test_a_clean_sweep_still_admits_doubt(self):
        lo, hi = ar.wilson(7, 7)
        assert lo < 100 and hi <= 100


class TestClassify:
    @pytest.mark.parametrize("truth,got,want", [
        ("4", "4", "correct"),
        ("4", "<illegible>", "declined to read"),
        ("<blank>", "yes", "answered an empty field"),
        ("yes", "<blank>", "called a filled field empty"),
        ("14", "141", "ran two lines together"),
        ("3", "8", "wrong number"),
        ("achilles", "achilles tendon", "wrong text"),
    ])
    def test_each_failure_is_named_apart(self, truth, got, want):
        assert ar.classify(truth, got) == want

    def test_a_declined_blank_is_not_counted_as_an_invented_answer(self):
        # Declining to read an empty field wastes a minute; answering it puts
        # a number nobody wrote into the study. They must not share a bucket.
        assert ar.classify("<blank>", "<illegible>") == "declined to read"


class TestBuild:
    def _sheet(self, tmp_path, rows):
        path = tmp_path / "scored.xlsx"
        pd.DataFrame(rows).to_excel(path, index=False)
        return path

    def _row(self, **kw):
        base = {"participant": "VPT001", "field_key": "mileage", "field_kind": "number",
                "ground_truth": "4", "result": "4", "match": True}
        base.update(kw)
        return base

    def test_participant_id_is_left_out_of_the_rate(self, tmp_path):
        rows = [self._row(), self._row(field_key="participant_id", ground_truth="VPT001",
                                       result="VPT009")]
        text = ar.build(self._sheet(tmp_path, rows))
        assert "1 of 1 read correctly" in text

    def test_blank_section_counts_only_the_ones_given_an_answer(self, tmp_path):
        rows = [
            self._row(ground_truth="[blank]", result="7"),
            self._row(ground_truth="[blank]", result="[illegible]"),
            self._row(ground_truth="[blank]", result="[blank]"),
        ]
        text = ar.build(self._sheet(tmp_path, rows))
        assert "The reader put an answer in 1 of them" in text

    def test_no_blank_section_when_every_field_was_filled_in(self, tmp_path):
        text = ar.build(self._sheet(tmp_path, [self._row()]))
        assert "Fields nobody filled in" not in text
