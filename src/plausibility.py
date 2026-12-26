"""Ranges a form answer cannot leave and still be something somebody wrote.

These forms stack their answer rules about forty pixels apart, so a reader
can take in the line above or below and read two rows as one number: 1 mile
becomes 147, an empty rule under a 5 becomes 15. Two readings cannot catch
it when both make the same mistake and agree on the wrong answer.

A range check can, because the merged number is never close: it is an extra
digit wide. These caps are deliberately loose -- they are there to catch
impossible answers, not to second-guess unusual ones.
"""
import re

# field: (largest value that is still a real answer, why that is the ceiling)
LIMITS = {
    "days_ran": (7, "days in a week"),
    "days_exercised": (7, "days in a week"),
    "exercises_per_session": (12, "the handout lists about ten"),
    "mileage": (60, "weekly miles for an injured recreational runner"),
    "distance_per_week": (60, "weekly miles"),
    "running_minutes": (600, "weekly minutes of running"),
    "age": (70, "the age range this study recruited"),
    "pain_now": (10, "the scale runs 0-10"),
    "pain_usual": (10, "the scale runs 0-10"),
    "pain_best": (10, "the scale runs 0-10"),
    "pain_worst": (10, "the scale runs 0-10"),
}

# Only a bare number is checked. "28k", "0-5" and "5 (3 sets)" are somebody
# writing in their own units, which is a transcription question, not a range
# one, and the reader who typed them has already seen the page.
_BARE_NUMBER = re.compile(r"^~?\s*(\d+(?:\.\d+)?)\s*$")


def out_of_range(field, value):
    """(number, cap, why) when `value` is past what `field` can hold, else None."""
    if field not in LIMITS:
        return None
    match = _BARE_NUMBER.match(str(value or "").strip())
    if not match:
        return None
    number = float(match.group(1))
    cap, why = LIMITS[field]
    return (number, cap, why) if number > cap else None


# Weekly minutes and weekly miles are written on the same form, a line
# apart, and each one on its own can look perfectly ordinary -- 25 miles is
# a normal week and 4 minutes is a legible number. Together they say the
# participant ran a four-minute marathon. A range check cannot see that; the
# pace between the two fields can.
MIN_PACE, MAX_PACE = 3.0, 20.0   # minutes per mile


def pace_disagrees(fields):
    """(minutes, miles, pace) when the two running answers cannot both hold."""
    minutes = _BARE_NUMBER.match(str(fields.get("running_minutes") or "").strip())
    miles = _BARE_NUMBER.match(str(fields.get("distance_per_week") or "").strip())
    if not (minutes and miles):
        return None
    minutes, miles = float(minutes.group(1)), float(miles.group(1))
    if miles <= 0 or minutes <= 0:
        return None
    pace = minutes / miles
    return (minutes, miles, pace) if not MIN_PACE <= pace <= MAX_PACE else None


def check(fields):
    """Yield (field, detail) for every answer in `fields` that cannot be right."""
    for field, value in fields.items():
        hit = out_of_range(field, value)
        if hit:
            number, cap, why = hit
            number = int(number) if number == int(number) else number
            yield field, f"{number} is past {cap} -- {why}"

    hit = pace_disagrees(fields)
    if hit:
        minutes, miles, pace = hit
        tidy = lambda n: int(n) if n == int(n) else n
        detail = (f"{tidy(minutes)} min over {tidy(miles)} miles is "
                  f"{pace:.1f} min/mile -- one of the two was misread")
        yield "running_minutes", detail
