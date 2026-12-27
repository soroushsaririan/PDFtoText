from types import SimpleNamespace

import pytest

import consensus

import field_extraction as fx
from field_extraction import NOT_DOCUMENTED, UNCERTAIN

# A small label set covering all four kinds the extractor handles.
LABELS = [
    ("Participant ID:", "participant_id", "text"),
    ("Days ran this week:", "days_ran", "number"),
    ("Confident in correct running form?", "confident_form", "yesno"),
    ("Therapist / participant notes:", "notes", "text"),
]


class TestClean:
    def test_collapses_internal_whitespace(self):
        assert fx._clean("  a\t b\n c ") == "a b c"

    def test_all_whitespace_becomes_empty(self):
        assert fx._clean("   \n\t ") == ""


class TestLooksIllegible:
    @pytest.mark.parametrize(
        "value",
        [
            "",
            "   ",
            "[illegible]",
            "[scratched out]",
            "[VLM error: boom]",
            "[vlm unavailable: out of memory]",
            "[trocr unavailable: model not found]",
        ],
    )
    def test_illegible_markers(self, value):
        assert fx._looks_illegible(value)

    @pytest.mark.parametrize("value", ["3", "VPT001", "felt fine today"])
    def test_real_values(self, value):
        assert not fx._looks_illegible(value)


def _page(*reads):
    return SimpleNamespace(field_reads=list(reads))


def _agreed(key, value):
    return SimpleNamespace(key=key, value=value, status=consensus.AGREED, crop_path="/pages/page_01.png",
                           readings=[["page@1600", "json", value], ["page@1280", "json", value]])


class TestExtractFields:
    def test_a_field_the_model_did_not_return_is_not_documented(self):
        fields, raw = fx.extract_fields([_page()], LABELS)
        assert fields["days_ran"] == NOT_DOCUMENTED
        assert raw["days_ran"] is None

    def test_number_field_pulls_the_number_out_of_prose(self):
        fields, _ = fx.extract_fields([_page(_agreed("days_ran", "3 days"))], LABELS)
        assert fields["days_ran"] == "3"

    def test_number_field_without_digits_is_uncertain(self):
        fields, _ = fx.extract_fields([_page(_agreed("days_ran", "some"))], LABELS)
        assert fields["days_ran"] == UNCERTAIN

    @pytest.mark.parametrize("said, kept", [("Yes", "Yes"), ("no", "No"), ("Yes/No", UNCERTAIN)])
    def test_yesno_comes_from_the_page_read(self, said, kept):
        fields, _ = fx.extract_fields([_page(_agreed("confident_form", said))], LABELS)
        assert fields["confident_form"] == kept

    def test_unanswered_yesno_is_not_documented(self):
        fields, _ = fx.extract_fields([_page(_agreed("confident_form", consensus.BLANK))], LABELS)
        assert fields["confident_form"] == NOT_DOCUMENTED

    def test_text_whitespace_is_collapsed(self):
        fields, _ = fx.extract_fields([_page(_agreed("notes", "felt  fine\n today"))], LABELS)
        assert fields["notes"] == "felt fine today"


class TestExtractCheckedOptions:
    def test_marked_options_come_back_in_form_order(self):
        p = _page(_agreed("exercise_types", "Core Strength; Hip Strength"))
        got = fx.extract_checked_options([p], "exercise_types", ["Hip Strength", "Core Strength", "Stretching"])
        assert got == ["Hip Strength", "Core Strength"]

    def test_no_read_means_nothing_marked(self):
        assert fx.extract_checked_options([_page()], "exercise_types", ["Hip Strength"]) == []


class TestRecordWrappers:
    def test_weekly_record_attaches_option_lists(self):
        p = _page(_agreed("days_ran", "2"), _agreed("exercise_types", "Hip Strength"),
                  _agreed("cues_list", ""))
        fields, _ = fx.extract_weekly_record([p])
        assert fields["days_ran"] == "2"
        assert fields["exercise_types"] == ["Hip Strength"]
        assert fields["cues_list"] == []

    def test_weekly_record_defaults_exercise_types_when_none_checked(self):
        fields, _ = fx.extract_weekly_record([_page()])
        assert fields["exercise_types"] == [NOT_DOCUMENTED]

    def test_intake_final_exit_wrappers_return_their_label_keys(self):
        for extractor, expected_key in (
            (fx.extract_intake_record, "injury_diagnosis"),
            (fx.extract_final_record, "days_exercised"),
            (fx.extract_exit_record, "would_recommend"),
        ):
            fields, _ = extractor([_page()])
            assert fields[expected_key] == NOT_DOCUMENTED


class TestLoadKeywords:
    def test_reads_lines_skipping_comments_and_blanks(self, tmp_path):
        f = tmp_path / "kw.txt"
        f.write_text("# a comment\n\npain\n  swelling  \n#another\n", encoding="utf-8")
        assert fx.load_keywords(str(f)) == ["pain", "swelling"]

    def test_missing_file_returns_empty_list(self, tmp_path):
        assert fx.load_keywords(str(tmp_path / "nope.txt")) == []


class TestKeywordSearch:
    def test_case_insensitive_hit_with_surrounding_context(self):
        text = "The participant reported sharp PAIN in the left knee after running."
        hits = fx.keyword_search(text, ["pain"])
        assert len(hits) == 1
        assert hits[0]["keyword"] == "pain"
        assert "knee" in hits[0]["context"]

    def test_every_occurrence_is_reported(self):
        assert len(fx.keyword_search("pain pain pain", ["pain"])) == 3

    def test_no_match_yields_no_hits(self):
        assert fx.keyword_search("all clear", ["pain"]) == []

    def test_context_window_is_bounded_by_context_chars(self):
        text = "x" * 200 + "pain" + "y" * 200
        hit = fx.keyword_search(text, ["pain"], context_chars=10)[0]
        assert hit["context"] == "x" * 10 + "pain" + "y" * 10


def _read(key, value, status, readings=None):
    return SimpleNamespace(key=key, value=value, status=status, crop_path=f"/crops/{key}.png",
                           readings=readings or [["raised", "answer", value]])


class TestPageReads:
    """Every field comes from the field_reads page_reader attaches to a page."""

    def _page(self, *reads, lines=()):
        return SimpleNamespace(lines=list(lines), field_reads=list(reads))

    def test_agreed_read_becomes_the_value(self):
        p = self._page(_read("days_ran", "3", consensus.AGREED))
        fields, raw = fx.extract_fields([p], LABELS)
        assert fields["days_ran"] == "3"
        assert raw["days_ran"] == "raised/answer: 3"

    def test_illegible_read_is_uncertain(self):
        p = self._page(_read("days_ran", "[illegible]", consensus.ILLEGIBLE))
        fields, _ = fx.extract_fields([p], LABELS)
        assert fields["days_ran"] == UNCERTAIN

    def test_blank_read_is_not_documented(self):
        p = self._page(_read("notes", consensus.BLANK, consensus.AGREED))
        fields, _ = fx.extract_fields([p], LABELS)
        assert fields["notes"] == NOT_DOCUMENTED

    def test_legible_read_on_a_later_page_beats_an_illegible_one(self):
        first = self._page(_read("days_ran", "[illegible]", consensus.ILLEGIBLE))
        second = self._page(_read("days_ran", "4", consensus.AGREED))
        fields, _ = fx.extract_fields([first, second], LABELS)
        assert fields["days_ran"] == "4"

    def test_review_lists_only_disagreements(self):
        p = self._page(
            _read("days_ran", "3", consensus.AGREED),
            _read("participant_id", "VPT012", consensus.REVIEW,
                  [["raised", "answer", "VPT012"], ["raised", "discriminative", "VPT002"]]),
        )
        review = fx.field_review([p], LABELS)
        assert list(review) == ["participant_id"]
        assert review["participant_id"]["value"] == "VPT012"
        assert review["participant_id"]["readings"] == "raised/answer: VPT012; raised/discriminative: VPT002"
        assert review["participant_id"]["crop"] == "/crops/participant_id.png"


class TestSingleReadReview:
    def _single(self, key, value, status):
        return SimpleNamespace(key=key, value=value, status=status, crop_path="/pages/page_01.png",
                               readings=[["page@1600", "json", value]])

    def test_a_single_read_is_not_queued_for_lack_of_a_second(self):
        p = SimpleNamespace(field_reads=[self._single("days_ran", "3", consensus.REVIEW)])
        assert fx.field_review([p], LABELS) == {}

    def test_a_single_read_the_model_could_not_read_is_queued(self):
        p = SimpleNamespace(field_reads=[self._single("days_ran", "[illegible]", consensus.ILLEGIBLE)])
        assert list(fx.field_review([p], LABELS)) == ["days_ran"]


class TestPrintedEcho:
    def test_exercise_table_headings_dropped(self):
        got = fx.strip_printed("Taking breaks when needed Week 5 Exercise Performance Exercise Form Correct? "
                               "Observations made by PT Hip Strength Yes SLS add weights Foot Strength Yes")
        assert got == "SLS add weights"

    def test_question_only_is_empty(self):
        assert fx.strip_printed("Overall summary / therapist notes:") == ""

    def test_exercise_words_in_a_real_note_kept(self):
        assert fx.strip_printed("Stretching daily, Other runs fine") == "Stretching daily, Other runs fine"

    def test_echo_on_earlier_page_gives_way_to_real_note(self):
        pages = [SimpleNamespace(field_reads=[_read("notes", "Overall summary / therapist notes:", consensus.REVIEW)]),
                 SimpleNamespace(field_reads=[_read("notes", "referral made", consensus.REVIEW)])]
        fields, _ = fx.extract_final_record(pages)
        assert fields["notes"] == "referral made"

    def test_echo_only_note_is_not_documented(self):
        pages = [SimpleNamespace(field_reads=[_read("notes", "Final Visit", consensus.REVIEW)])]
        fields, _ = fx.extract_final_record(pages)
        assert fields["notes"] == NOT_DOCUMENTED
