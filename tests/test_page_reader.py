from PIL import Image

import page_reader as pr


def reply(text):
    return lambda image, prompt, max_new_tokens: text


class TestJsonFrom:
    def test_a_fenced_object(self):
        assert pr._json_from('```json\n{"a": "1"}\n```') == {"a": "1"}

    def test_prose_around_a_list(self):
        assert pr._json_from('Here: [{"day": 1}] done') == [{"day": 1}]

    def test_no_json_at_all(self):
        assert pr._json_from("I can't read this") is None


class TestFormPrompt:
    def test_every_field_but_participant_id_is_asked_for(self):
        prompt = pr.form_prompt("weekly")
        assert '"pain_worst"' in prompt and '"cues_used"' in prompt
        assert "participant_id" not in prompt

    def test_pain_fields_are_asked_as_pain(self):
        assert pr.field_kind("pain_now", "number") == "pain"


class TestReadFormPage:
    def test_unknown_keys_are_dropped_and_nulls_become_empty(self):
        values, _ = pr.read_form_page(Image.new("RGB", (100, 100)), "exit",
                                      reply('{"satisfaction": "great", "would_recommend": null, "shoe": "9"}'))
        assert values == {"satisfaction": "great", "would_recommend": ""}

    def test_an_unparseable_reply_reads_nothing(self):
        values, raw = pr.read_form_page(Image.new("RGB", (100, 100)), "exit", reply("no idea"))
        assert values == {} and raw == "no idea"


class TestReadLogPage:
    def test_blank_cells_are_left_out_of_the_row(self):
        days, _ = pr.read_log_page(Image.new("RGB", (100, 100)), reply(
            '[{"day": "Day 2", "completed": "[blank]", "exercise_count": "5", "running": ""}]'))
        assert days == [{"day": 2, "exercise_count": "5"}]

    def test_rows_wrapped_in_an_object_are_found(self):
        days, _ = pr.read_log_page(Image.new("RGB", (100, 100)), reply('{"rows": [{"day": 1, "running": "3 mi"}]}'))
        assert days == [{"day": 1, "running": "3 mi"}]


class TestClassify:
    def test_kind_and_turn(self):
        assert pr.classify_page(Image.new("RGB", (100, 100)), reply("LOG LEFT")) == ("log", 270)

    def test_an_unrecognised_reply_is_other_and_upright(self):
        assert pr.classify_page(Image.new("RGB", (100, 100)), reply("a form")) == ("other", 0)


class TestChecklists:
    def test_options_are_matched_loosely_and_spelled_as_printed(self):
        got = pr.read_checklists(Image.new("RGB", (100, 100)),
                                 reply('{"exercise_types": ["hip strength", "Core-Strength"], "cues_list": ["nope"]}'))
        assert got == {"exercise_types": ["Hip Strength", "Core Strength"], "cues_list": []}


class TestShownSize:
    def test_large_pages_shrink_to_the_long_side(self):
        assert max(pr.shown_size(Image.new("RGB", (2400, 3000)), 1600).size) == 1600

    def test_small_pages_are_not_enlarged(self):
        assert pr.shown_size(Image.new("RGB", (500, 700)), 1600).size == (500, 700)
