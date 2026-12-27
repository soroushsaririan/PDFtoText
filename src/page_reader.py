"""Read a form page by showing the model the whole page.

There is no OCR text layer and no label search in front of the model: it
sees the page exactly as scanned and returns every field the form asks for
in one JSON reply. That removes the stage where Tesseract had to find each
printed label before anything could be read -- a stage whose own misreads
(an "i" read as "j", a label split over two lines) silently lost the field
-- and it costs one model call per page instead of two per field.

PDF pages are rasterised, not converted to text: the local model takes
pixels, and the scans have no text layer to convert anyway.
"""

import json
import re

from PIL import Image

import consensus
import field_extraction as fx

# Long side the page is shown at. The model's vision tokens grow with area,
# and above this the handwriting gains no legibility on these scans.
PAGE_LONG_SIDE = 1600

FORM_LABELS = {
    "weekly": fx.WEEKLY_LABELS,
    "intake": fx.INTAKE_LABELS,
    "final": fx.FINAL_LABELS,
    "exit": fx.EXIT_LABELS,
}

PAGE_KINDS = ("weekly", "intake", "final", "exit", "log", "other")

LOG_COLUMNS = ("completed", "exercise_count", "running")

FORM_MAX_TOKENS = 700
LOG_MAX_TOKENS = 900
CLASSIFY_MAX_TOKENS = 24

ROTATIONS = {"upright": 0, "right": 90, "left": 270, "upside_down": 180}


def field_kind(key, kind):
    return "pain" if key.startswith("pain_") else kind


def shown_size(image, long_side=PAGE_LONG_SIDE):
    w, h = image.size
    scale = long_side / max(w, h)
    if scale >= 1:
        return image
    return image.resize((round(w * scale), round(h * scale)), Image.LANCZOS)


_KIND_RULES = {
    "number": "the number written, digits only",
    "pain": "the number 0-10 written or circled on the pain scale",
    "text": "the handwritten words, copied exactly",
    "yesno": 'whichever of the printed "Yes" / "No" is circled, ticked or underlined',
}

# Some Yes/No questions also have a line to say what ("Did you participate
# in any other exercise?"). Without this the model copied that line into
# the answer instead of giving Yes.
YESNO_ONLY = '- A Yes/No field is answered with exactly "Yes" or "No"; ignore any words written beside it.\n'


# Which questions each page of a form prints. Asked for a question that is
# not on the page, the model answers it anyway -- on page 1 of a CRF it gave
# four pain scores and a therapist note that exist nowhere on that page --
# so each page is asked only its own. Taken from where the printed labels
# were found across all 509 study pages; a page not listed has no
# questions (CRF pages 2 and 4) and is not read.
_WEEKLY_P1 = ("date", "weekly_visit", "tester", "days_exercised", "exercises_per_session", "too_difficult",
              "confident_form", "cues_used", "days_ran", "mileage", "running_minutes", "other_exercise",
              "pain_now", "pain_usual", "pain_best", "pain_worst")
PAGE_FIELDS = {
    "intake": {1: ("tester", "age", "distance_per_week", "running_minutes"),
               3: ("injury_diagnosis", "injury_location", "pain_now", "pain_usual", "pain_best", "pain_worst")},
    "final": {1: ("age", "distance_per_week", "running_minutes"),
              3: ("days_exercised", "exercises_per_session", "too_difficult", "confident_form",
                  "pain_now", "pain_usual", "pain_best", "pain_worst", "notes"),
              4: ("notes",)},
    # The worst-pain question falls on page 1 or page 2 depending on how the
    # form printed (12 and 26 of 38 files).
    "weekly": {1: _WEEKLY_P1, 2: ("pain_worst", "notes")},
    "exit": {1: ("satisfaction", "would_recommend", "comments"),
             2: ("satisfaction", "would_recommend", "comments")},
}


def page_fields(form, page_number):
    """The (label, key, kind) entries printed on this page of this form."""
    keys = PAGE_FIELDS[form].get(page_number, ())
    return [entry for entry in FORM_LABELS[form] if entry[1] in keys]


def form_prompt(form, page_number=1):
    lines = []
    for label, key, kind in page_fields(form, page_number):
        fk = field_kind(key, kind)
        lines.append(f'- "{key}": printed question "{label}" -> {_KIND_RULES[fk]}')
    keys = ", ".join(f'"{k}"' for _, k, _ in page_fields(form, page_number))
    return (
        "This is one page of a printed clinical form that was filled in by hand.\n"
        "For each field below that appears on THIS page, report what was written by hand "
        "next to the printed question.\n\n"
        + "\n".join(lines)
        + "\n\nRules:\n"
        "- Use \"[blank]\" if the question is on this page but nothing was written or marked for it.\n"
        "- Use \"[illegible]\" only if something is written but you cannot read it.\n"
        "- For Yes/No questions both words are printed on the form; only a mark made by hand counts.\n"
        + YESNO_ONLY +
        "- Leave out any field whose printed question is not on this page.\n"
        "- Do not guess from other answers; report only what is on the page.\n\n"
        f"Reply with one JSON object using only these keys: {keys}. No other text."
    )


LOG_PROMPT = (
    "This page should be a weekly Exercise Log: a table with one row per day (Day 1 to Day 7).\n"
    "Read each day row straight across, staying on that row. For each day, copy what is written in three "
    "columns:\n"
    '- "completed": the "Completed the exercise as prescribed" column (the mark may sit in the narrow box '
    'just right of it) -> exactly as written, e.g. "Y", "N", "yes", "no", "X", or "CHECK" for a tick\n'
    '- "exercise_count": the "Number of exercises completed" column -> the number written in THIS row\n'
    '- "running": the "Participation in Running & other" column -> copy exactly what is written, '
    "including distances and times\n"
    'Many cells are empty: use "[blank]" for an empty cell, and never repeat a value from another row. '
    'Use "[illegible]" only for writing you cannot read.\n'
    "If the page has no Day 1-7 table (directions, a notes page, a cover page), reply [].\n\n"
    'Otherwise reply with a JSON list of 7 objects: {"day": 1, "completed": ..., "exercise_count": ..., '
    '"running": ...}. No other text.'
)

# Asked only when LOG_PROMPT gets nothing back. LOG_PROMPT turns away any
# page without all seven days, so a table split over two pages (Day 1-4,
# then Day 5-7) was read as no table at all. Asking every page this way
# instead scored 17/21 on the hand-checked log key against LOG_PROMPT's 19/21.
PARTIAL_LOG_PROMPT = LOG_PROMPT.replace(
    "This page should be a weekly Exercise Log: a table with one row per day (Day 1 to Day 7).\n",
    "This page should be a weekly Exercise Log: a table with one row per day. The table is often split "
    "over two pages, so this page may show only some of the days (for example Day 1-4, or Day 5-7).\n",
).replace(
    "If the page has no Day 1-7 table (directions, a notes page, a cover page), reply [].\n\n"
    'Otherwise reply with a JSON list of 7 objects:',
    "If the page has no day rows at all (directions, a notes page, a cover page), reply [].\n\n"
    "Otherwise reply with a JSON list with one object for each day row on this page:",
)
assert PARTIAL_LOG_PROMPT.count("split") == 1 and "each day row" in PARTIAL_LOG_PROMPT

CLASSIFY_PROMPT = (
    "What is this page? Answer with two words separated by a space.\n"
    "First word, the document: WEEKLY (weekly physical therapy session form), INTAKE (CRF visit 1 form), "
    "FINAL (final CRF visit form), EXIT (exit survey), LOG (exercise log table with Day 1-7 rows), "
    "or OTHER (anything else, including a page of directions or a notes page with no table).\n"
    "Second word, how the printed text is turned: UPRIGHT, RIGHT (rotated 90 degrees clockwise), "
    "LEFT (rotated 90 degrees counter-clockwise) or UPSIDE_DOWN."
)


def _json_from(text):
    """The first JSON object or list in a model reply, tolerating a code fence."""
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    # Whichever bracket opens first is the outer value: a list of rows
    # starts with "[" and holds "{"s that must not be taken on their own.
    pairs = sorted((("{", "}"), ("[", "]")), key=lambda p: (text.find(p[0]) == -1, text.find(p[0])))
    for opener, closer in pairs:
        start, end = text.find(opener), text.rfind(closer)
        if start != -1 and end > start:
            try:
                return json.loads(text[start:end + 1])
            except json.JSONDecodeError:
                continue
    return None


def classify_page(image, generate):
    """(page kind, degrees to rotate the image so its text is upright)."""
    reply = generate(shown_size(image, 1000), CLASSIFY_PROMPT, CLASSIFY_MAX_TOKENS).upper()
    words = re.findall(r"[A-Z_]+", reply)
    kind = next((w.lower() for w in words if w.lower() in PAGE_KINDS), "other")
    turn = next((ROTATIONS[w.lower()] for w in words if w.lower() in ROTATIONS), 0)
    return kind, turn


def read_form_page(image, form, generate, long_side=PAGE_LONG_SIDE, page_number=1):
    """({key: reply text} for the fields printed on this page of `form`,
    the raw reply). A page with no questions is not sent to the model."""
    if not page_fields(form, page_number):
        return {}, ""
    reply = generate(shown_size(image, long_side), form_prompt(form, page_number), FORM_MAX_TOKENS)
    parsed = _json_from(reply)
    if not isinstance(parsed, dict):
        return {}, reply
    known = {key for _, key, _ in page_fields(form, page_number)}
    return {k: "" if v is None else str(v) for k, v in parsed.items() if k in known}, reply


CHECKLISTS = {
    "exercise_types": fx.EXERCISE_OPTIONS,
    "cues_list": fx.CUE_OPTIONS,
}

CHECKLIST_PROMPT = (
    "This page of a weekly physical therapy form has printed checklists with a box beside each option.\n"
    + "\n".join(f'- "{key}": options {", ".join(opts)}' for key, opts in CHECKLISTS.items())
    + "\nFor each checklist, list only the options whose box was marked by hand (tick, cross, fill or circle). "
    "Use an empty list if none are marked or the checklist is not on this page.\n"
    'Reply with one JSON object: {"exercise_types": [...], "cues_list": [...]}. No other text.'
)


def read_checklists(image, generate):
    """{checklist key: [options marked]}, options spelled as the form prints them."""
    parsed = _json_from(generate(shown_size(image), CHECKLIST_PROMPT, 200))
    if not isinstance(parsed, dict):
        return {}
    out = {}
    for key, options in CHECKLISTS.items():
        said = parsed.get(key) or []
        said = {re.sub(r"[^a-z]", "", str(s).lower()) for s in said} if isinstance(said, list) else set()
        out[key] = [opt for opt in options if re.sub(r"[^a-z]", "", opt.lower()) in said]
    return out


def read_log_page(image, generate):
    """Day rows in exercise_log's shape, or [] if the reply wasn't a table."""
    days, reply = _log_rows(generate(shown_size(image), LOG_PROMPT, LOG_MAX_TOKENS))
    if not days:
        days, reply = _log_rows(generate(shown_size(image), PARTIAL_LOG_PROMPT, LOG_MAX_TOKENS))
    return days, reply


def _log_rows(reply):
    parsed = _json_from(reply)
    if isinstance(parsed, dict):
        parsed = next((v for v in parsed.values() if isinstance(v, list)), None)
    if not isinstance(parsed, list):
        return [], reply
    days = []
    for row in parsed:
        if not isinstance(row, dict):
            continue
        try:
            day = int(re.search(r"\d+", str(row.get("day"))).group(0))
        except (AttributeError, ValueError):
            continue
        entry = {"day": day}
        for col in LOG_COLUMNS:
            value = str(row.get(col, "")).strip()
            if consensus.canonical(value) not in (consensus.BLANK, None):
                entry[col] = value
        days.append(entry)
    return days, reply
