"""Turn the weekly Exercise Log's day rows into weekly totals.

This is a different document from the weekly VPT session form: a table of
seven day rows rather than "question: answer" pairs. 35 of the study's 72
participant-weeks have an Exercise Log and no session form. page_reader
reads the rows off the page; this module parses what was written in them
(ticks, exercise counts, "5 run, 15 bike") and sums the week.
"""

import re
from collections import Counter

DAYS = range(1, 8)

MILES_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:mi\b|mile)", re.I)
BARE_NUMBER_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*$")
# Participants mark the column with a tick, "yes", or a bare Y / N.
DONE_RE = re.compile(r"check|tick|yes|done|✓|✔|^\s*y\s*$", re.I)
NOT_DONE_RE = re.compile(r"^\s*(x|×|cross|no|n|blank|none|-+)\s*$", re.I)
RAN_RE = re.compile(r"\b(ran|run|jog)", re.I)
# "5 run", "8.5 run, 15 bike", "6run", "4.2 mile run" -- a distance written
# immediately before the word for the activity, which is how most of the
# study's logs record a run and how none of them record anything else.
RUN_DISTANCE_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:miles?|mi)?\s*(?:run\w*|ran\b|jog\w*)", re.I)
# Walking and hiking share the running column and the running units
# ("5 miles walking", "Walk 4 km", "3 miles, 2 miles hiked"). The whole
# phrase is cut out before parsing, so what is left of the cell is the run,
# if there was one. A distance after "run-" is the run's ("Recovery run-1
# mile Hike 2.75 mile").
_DISTANCE_UNIT = r"(?:miles?|mi|km|minutes|minute|mins|min)\b"
_WALK_WORD = r"(?:walk|hike|hiking|hiked)\w*"
WALK_PHRASE_RE = re.compile(
    rf"(?<!run-)(?<!run )\b\d+(?:\.\d+)?\s*(?:{_DISTANCE_UNIT})?\s*{_WALK_WORD}"
    rf"|(?:light |fast )?{_WALK_WORD}\s*-?\s*(?:\d+(?:\.\d+)?\s*(?:{_DISTANCE_UNIT})?)?",
    re.I,
)
CROSS_TRAINING_RE = re.compile(r"\b(bike|biking|bicycl|cycl|swim|swam|yoga|elliptical|row|lift)", re.I)
MINUTES_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:minutes|minute|mins|min)\b", re.I)
HOURS_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:hours|hour|hrs|hr)\b", re.I)
CLOCK_RE = re.compile(r"\b(\d{1,2}):([0-5]\d)\b")


def parse_miles(text):
    """Miles recorded in the "Participation in Running & other?" cell.

    The column mixes running with everything else ("2.15 miles",
    "28 mile bike", "400 metre swim"), so only an explicit mile figure
    counts, and a bare number is taken as miles because that is how most
    participants write it.
    """
    if text is None:
        return None
    text = WALK_PHRASE_RE.sub(" ", str(text))
    # A distance attached to the word "run" is the one figure in the cell
    # that can only be running, so it wins over a loose "<n> miles" --
    # "8.5 run, 15 bike" is 8.5 miles of running.
    attached = RUN_DISTANCE_RE.search(text)
    if attached:
        return float(attached.group(1))
    if CROSS_TRAINING_RE.search(text) and not RAN_RE.search(text):
        return None
    hit = MILES_RE.search(text)
    if hit:
        return float(hit.group(1))
    bare = BARE_NUMBER_RE.match(text)
    return float(bare.group(1)) if bare else None


def completed_day(text):
    """True/False/None for one "Completed the exercise as prescribed" cell."""
    if text is None:
        return None
    text = str(text).strip()
    if not text:
        return None
    if NOT_DONE_RE.match(text):
        return False
    if DONE_RE.search(text):
        return True
    return None


def ran_day(text):
    """Whether this "Participation in Running & other?" cell records a run.

    The column mixes running with everything else, and plenty of entries
    name a run without a distance ("20 minutes running") -- so the day
    counts towards days_ran even when no mileage can be parsed out of it.
    A cell that names only cross-training does not count.
    """
    if text is None:
        return False
    text = WALK_PHRASE_RE.sub(" ", str(text)).strip()
    if not text:
        return False
    if RAN_RE.search(text) or RUN_DISTANCE_RE.search(text):
        return True
    if CROSS_TRAINING_RE.search(text):
        return False
    return parse_miles(text) is not None


def parse_minutes(text):
    """Minutes spent running in one cell, or None.

    Only read off a cell that is running and nothing else: "30 minutes
    running, 1 hour biking" would otherwise contribute the hour on the bike
    to the week's running minutes. An explicit hour/minute wording wins over
    a bare clock time, so "1 hour 5 minutes" isn't also counted as 1:05.
    """
    if text is None:
        return None
    text = WALK_PHRASE_RE.sub(" ", str(text))
    if CROSS_TRAINING_RE.search(text):
        return None
    total = sum(float(m) * 60 for m in HOURS_RE.findall(text))
    minutes = MINUTES_RE.findall(text)
    if minutes:
        total += sum(float(m) for m in minutes)
    elif not total:
        clock = CLOCK_RE.search(text)
        if not clock:
            return None
        total = int(clock.group(1)) + int(clock.group(2)) / 60
    return total or None


def _modal(values):
    """The most common value; the smallest of them if several tie.

    Picking by Counter order alone made the answer depend on set iteration
    order, which is how a week reading 0, 2, 0, 2, 3 came out as 0.
    """
    tally = Counter(values)
    most = max(tally.values())
    modal = min(value for value, count in tally.items() if count == most)
    # A count of exercises is always whole; "2.0" in the study's CSV is just
    # an artefact of parsing it as a float.
    return int(modal) if modal == int(modal) else modal


def summarize(days):
    """Weekly totals from the per-day rows.

    Only the questions the Exercise Log actually asks are reported.
    "Days completed the exercise as prescribed" is the same question the
    session form asks, so it fills the same column; the session form's
    pain_now/usual/worst have no counterpart here (the log asks for pain
    *per exercise session*), so they are deliberately left out rather than
    filled with something that means something else.
    """
    out = {}

    exercised = recorded = 0
    for day in days:
        mark = completed_day(day.get("completed"))
        count = _as_number(day.get("exercise_count"))
        if mark is None and count is None:
            continue
        recorded += 1
        # Most participants leave the tick box empty and write a number of
        # exercises instead, so a positive count is itself the record that
        # the day was done -- and a count of 0 says it wasn't.
        if mark is True or (mark is None and count > 0):
            exercised += 1
    if recorded:
        out["days_exercised"] = exercised

    # A day with 0 exercises is not a session, so it says nothing about how
    # many exercises a session holds.
    counts = [_as_number(d.get("exercise_count")) for d in days]
    counts = [c for c in counts if c is not None and c > 0]
    if counts:
        out["exercises_per_session"] = _modal(counts)

    ran = [d.get("running") for d in days if ran_day(d.get("running"))]
    if ran:
        out["days_ran"] = len(ran)
        miles = [m for m in (parse_miles(t) for t in ran) if m is not None]
        if miles:
            out["mileage"] = round(sum(miles), 2)
        minutes = [m for m in (parse_minutes(t) for t in ran) if m is not None]
        if minutes:
            out["running_minutes"] = round(sum(minutes))
    return out


# A single day's entry beyond these is far likelier to be a misread digit
# than a real training session -- the study recruits injured recreational
# runners, and the model's known failure is inventing a digit ("4.1 miles"
# read as "41 miles", which put a 52-mile week in the output).
MAX_PLAUSIBLE_DAY_MILES = 30
MAX_PLAUSIBLE_WEEK_MILES = 100
MAX_PLAUSIBLE_DAY_MINUTES = 300
MAX_PLAUSIBLE_SESSION_EXERCISES = 20


def implausible(days, summary=None):
    """Log-derived figures a person should check against the cell.

    The per-day cells are read once each with no second pass to disagree
    with, so a consensus flag can never catch them; an out-of-range value
    is the only signal available.
    """
    summary = summary if summary is not None else summarize(days)
    concerns = []
    for day in days:
        text = day.get("running")
        miles = parse_miles(text) if ran_day(text) else None
        if miles is not None and miles > MAX_PLAUSIBLE_DAY_MILES:
            concerns.append(("mileage", f"day {day.get('day')}: {miles} miles", text))
        minutes = parse_minutes(text) if ran_day(text) else None
        if minutes is not None and minutes > MAX_PLAUSIBLE_DAY_MINUTES:
            concerns.append(("running_minutes", f"day {day.get('day')}: {round(minutes)} min", text))
        count = _as_number(day.get("exercise_count"))
        if count is not None and count > MAX_PLAUSIBLE_SESSION_EXERCISES:
            concerns.append(("exercises_per_session", f"day {day.get('day')}: {count} exercises",
                             day.get("exercise_count")))
    week_miles = summary.get("mileage")
    if week_miles is not None and week_miles > MAX_PLAUSIBLE_WEEK_MILES:
        concerns.append(("mileage", f"{week_miles} miles over the week", None))
    return concerns


def _as_number(text):
    if text is None:
        return None
    hit = re.search(r"\d+(?:\.\d+)?", str(text))
    return float(hit.group(0)) if hit else None
