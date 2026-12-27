import re

import consensus

NOT_DOCUMENTED = "Not documented"
UNCERTAIN = "Uncertain"

NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?")

EXERCISE_OPTIONS = [
    "Hip Strength", "Foot Strength", "Core Strength", "Plyometric",
    "Neuromuscular Control", "Stretching", "Other",
]
CUE_OPTIONS = [
    "Faster cadence", "Soft quiet steps", "Slight forward trunk lean",
    "Squeezing the gluteal muscles", "Tucking in the chin",
    "Keeping arms linear", "Abdominal tension", "Landing feet under hips",
    "Taking breaks when needed",
]

# Each entry is (printed question, key, kind). The printed question is what
# the model is told to look for on the page (page_reader.form_prompt), so
# keep it in the form's own wording.
WEEKLY_LABELS = [
    ("Participant ID:", "participant_id", "text"),
    ("Date:", "date", "text"),
    ("Weekly visit:", "weekly_visit", "number"),
    ("Tester:", "tester", "text"),
    ("Days completed the exercise as prescribed on handout", "days_exercised", "number"),
    ("Number of exercises completed in each session", "exercises_per_session", "number"),
    ("Any exercises that were too difficult?", "too_difficult", "yesno"),
    ("Were you confident that you had correct form?", "confident_form", "yesno"),
    # This question wraps onto a second printed line ("Were you able to
    # incorporate any cues on running / form into your training?") and the
    # Yes/No sits on that second line, which is the one to anchor on.
    ("form into your training?", "cues_used", "yesno"),
    ("How many days did you run this week?", "days_ran", "number"),
    ("What was the mileage this week?", "mileage", "number"),
    ("Total minutes running this week (min):", "running_minutes", "number"),
    ("Did you participate in any other exercise", "other_exercise", "yesno"),
    # Weekly says "overall body pain RIGHT NOW?", visit 1 and the final visit
    # say "body pain RIGHT NOW?" -- this suffix matches all three.
    ("body pain RIGHT NOW?", "pain_now", "number"),
    ("your USUAL pain level during the last week?", "pain_usual", "number"),
    ("your BEST pain level during the last week?", "pain_best", "number"),
    ("your WORST pain level during the last week?", "pain_worst", "number"),
    ("Therapist / participant notes:", "notes", "text"),
]

INTAKE_LABELS = [
    ("Participant ID:", "participant_id", "text"),
    ("Tester:", "tester", "text"),
    ("Age (yrs):", "age", "number"),
    # The printed form reads "Injury diagnosis (in known)" -- a typo on the
    # form itself, so match on the part that is stable.
    ("Injury diagnosis", "injury_diagnosis", "text"),
    ("Current injury location:", "injury_location", "text"),
    # The intake form asks the same two running-volume questions as the final
    # visit, giving every participant a baseline to compare against. They were
    # missing here, so the reader found them, read them, and the extraction
    # then dropped all 23 of them.
    ("Total distance running per week?", "distance_per_week", "number"),
    ("Total minutes of running a week", "running_minutes", "number"),
    ("body pain RIGHT NOW?", "pain_now", "number"),
    ("your USUAL pain level during the last week?", "pain_usual", "number"),
    ("your BEST pain level during the last week?", "pain_best", "number"),
    ("your WORST pain level during the last week?", "pain_worst", "number"),
]

FINAL_LABELS = [
    ("Participant ID:", "participant_id", "text"),
    ("Age (yrs):", "age", "number"),
    ("Days completed the exercise as prescribed on handout", "days_exercised", "number"),
    ("Number of exercises completed in each session", "exercises_per_session", "number"),
    ("Any exercises that were too difficult?", "too_difficult", "yesno"),
    # The final visit asks this differently from the weekly form.
    ("confident now that you have correct running form?", "confident_form", "yesno"),
    ("Total distance running per week?", "distance_per_week", "number"),
    ("Total minutes of running a week", "running_minutes", "number"),
    ("body pain RIGHT NOW?", "pain_now", "number"),
    ("your USUAL pain level during the last week?", "pain_usual", "number"),
    ("your BEST pain level during the last week?", "pain_best", "number"),
    ("your WORST pain level during the last week?", "pain_worst", "number"),
    ("Overall summary / therapist notes:", "notes", "text"),
]

EXIT_LABELS = [
    ("Participant ID:", "participant_id", "text"),
    ("Overall satisfaction with the program:", "satisfaction", "text"),
    ("Would you recommend this program?", "would_recommend", "yesno"),
    ("Additional comments:", "comments", "text"),
]


def _clean(text):
    return re.sub(r"\s+", " ", text).strip()


def _looks_illegible(text):
    t = text.strip()
    if (not t) or t in ("[illegible]", "[scratched out]"):
        return True
    # Model-loading failures come through as "[vlm unavailable: ...]" /
    # "[trocr unavailable: ...]" (engine "handwriting_error"); treat those as
    # illegible rather than letting the error string become the field value.
    low = t.lower()
    return low.startswith("[vlm") or "unavailable:" in low


# Free-text answers on the later CRF pages sit under printed text the model
# sometimes copies along with the handwriting: the question itself, the last
# running cue on the page before, and the exercise table ("Week 5 Exercise
# Performance ... Hip Strength Yes No"). Only the handwriting is the answer.
FREE_TEXT_KEYS = {"notes", "comments"}
_TABLE_ROWS = "|".join(re.escape(o) for o in EXERCISE_OPTIONS + ["Neuromuscular", "Control"])
PRINTED_ECHO_RE = re.compile(
    r"Overall summary\s*/\s*therapist notes:?|Therapist\s*/\s*participant notes:?|Additional comments:?"
    r"|Week \d+ Exercise Performance|Exercise\s+Form Correct\?|Form Correct\?|Observations made by PT"
    r"|Final Visit"
    r"|" + "|".join(re.escape(c) for c in CUE_OPTIONS)
    # a table row: the exercise followed by its printed Yes / No
    + r"|\b(?:" + _TABLE_ROWS + r")(?:\s+(?:" + _TABLE_ROWS + r"))?(?:\s+(?:Yes|No)\b)+",
    re.I)
# the exercise names as a bare printed list, nothing else
PRINTED_LIST_RE = re.compile(r"^(?:\s*(?:" + _TABLE_ROWS + r")\s*,?)+$", re.I)


def strip_printed(text):
    """A free-text answer with the form's own printed words taken out."""
    text = PRINTED_ECHO_RE.sub(" ", text)
    if PRINTED_LIST_RE.match(text):
        return ""
    return _clean(re.sub(r"^[\s,.;:/-]+|[\s,;:/-]+$", "", _clean(text)))


def _echo_only(read):
    return read.key in FREE_TEXT_KEYS and read.value not in (consensus.BLANK, "") \
        and not strip_printed(read.value)


def _label_reads(pages):
    """The first legible read per field key across pages (falling back to an
    illegible one). A free-text read that is only printed form text counts
    as no answer, so a real one on a later page is kept."""
    reads = {}
    for page in pages:
        for read in getattr(page, "field_reads", None) or []:
            current = reads.get(read.key)
            weak = current is not None and (current.status == consensus.ILLEGIBLE or _echo_only(current))
            if current is None or (weak and read.status != consensus.ILLEGIBLE and not _echo_only(read)):
                reads[read.key] = read
    return reads


def _value_from_read(read, kind):
    if read.status == consensus.ILLEGIBLE:
        return UNCERTAIN
    if read.value == consensus.BLANK:
        return NOT_DOCUMENTED
    if read.key in FREE_TEXT_KEYS:
        text = strip_printed(read.value)
        if text.lower() in ("", "blank", "[blank]"):
            return NOT_DOCUMENTED
        return UNCERTAIN if _looks_illegible(text) else text
    if kind == "number":
        m = NUMBER_RE.search(read.value)
        return m.group(0) if m else UNCERTAIN
    if kind == "yesno":
        answer = _clean(read.value).lower()
        return {"yes": "Yes", "no": "No"}.get(answer, UNCERTAIN)
    return _clean(read.value)


def _readings_text(read):
    return "; ".join(f"{variant}/{style}: {text}" for variant, style, text in read.readings)


def field_review(pages, label_set):
    """{key: entry} for every field in label_set whose readings didn't
    agree -- the value was kept, but a person should check it against the
    page.

    A single read (--passes 1) has nothing to disagree with, so only the
    fields it could not read at all are listed.
    """
    reads = _label_reads(pages)
    review = {}
    for label, key, kind in label_set:
        read = reads.get(key)
        if read is None or read.status == consensus.AGREED:
            continue
        if len(read.readings) < 2 and read.status != consensus.ILLEGIBLE:
            continue
        review[key] = {
            "label": label,
            "value": _value_from_read(read, kind),
            "status": read.status,
            "readings": _readings_text(read),
            "crop": read.crop_path,
        }
    return review


def extract_fields(pages, label_set):
    fields = {key: NOT_DOCUMENTED for _, key, _ in label_set}
    raw_reads = {key: None for _, key, _ in label_set}
    reads = _label_reads(pages)
    for label, key, kind in label_set:
        read = reads.get(key)
        if read is None:
            continue
        fields[key] = _value_from_read(read, kind)
        raw_reads[key] = _readings_text(read)
    return fields, raw_reads


def extract_checked_options(pages, key, options):
    read = _label_reads(pages).get(key)
    if read is None or not read.value:
        return []
    marked = {m.strip().lower() for m in read.value.split(";")}
    return [opt for opt in options if opt.lower() in marked]


def extract_weekly_record(pages):
    fields, raw = extract_fields(pages, WEEKLY_LABELS)
    fields["exercise_types"] = extract_checked_options(pages, "exercise_types", EXERCISE_OPTIONS) or [NOT_DOCUMENTED]
    fields["cues_list"] = extract_checked_options(pages, "cues_list", CUE_OPTIONS)
    merge_exercise_log(fields, pages)
    return fields, raw


def merge_exercise_log(fields, pages):
    """Fill weekly fields from an Exercise Log table where the session form
    didn't supply them.

    Half the study's participant-weeks have an Exercise Log and no session
    form at all, so without this they carry no data. Where both exist the
    session form wins: it is the clinician-completed record, and the log's
    totals are derived from seven separate handwritten cells.
    """
    for page in pages:
        for key, value in (getattr(page, "log_summary", None) or {}).items():
            if _looks_illegible(str(fields.get(key, ""))) or fields.get(key) in (None, NOT_DOCUMENTED):
                fields[key] = value
    return fields


def extract_intake_record(pages):
    return extract_fields(pages, INTAKE_LABELS)


def extract_final_record(pages):
    return extract_fields(pages, FINAL_LABELS)


def extract_exit_record(pages):
    return extract_fields(pages, EXIT_LABELS)


def load_keywords(path):
    keywords = []
    try:
        for line in open(path, encoding="utf-8"):
            line = line.strip()
            if line and not line.startswith("#"):
                keywords.append(line)
    except FileNotFoundError:
        pass
    return keywords


def keyword_search(text, keywords, context_chars=60):
    hits = []
    lower = text.lower()
    for kw in keywords:
        start = 0
        kw_lower = kw.lower()
        while True:
            idx = lower.find(kw_lower, start)
            if idx == -1:
                break
            snippet = text[max(0, idx - context_chars): idx + len(kw) + context_chars]
            hits.append({"keyword": kw, "context": _clean(snippet)})
            start = idx + len(kw)
    return hits
