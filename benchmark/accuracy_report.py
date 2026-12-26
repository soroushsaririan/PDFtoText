"""Turn a scored benchmark sheet into the accuracy write-up for a meeting.

    ./.venv/bin/python benchmark/accuracy_report.py
    ./.venv/bin/python benchmark/accuracy_report.py --scored <sheet.xlsx> --out report.md

Every number here is read from the scored sheet, so the write-up cannot
drift from the measurement. Each rate carries a 95% interval, because
several fields are scored on fewer than ten examples and a bare percentage
on seven rows invites a confidence nobody has earned.

The error table matters as much as the accuracy one: a field the model
declines to read ([illegible]) costs someone a minute of checking, while a
field it reads wrongly with confidence enters the study as data. Those are
not the same failure and are counted separately.
"""
import argparse
import math
import re
import sys
from pathlib import Path

import pandas as pd

BENCH_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BENCH_DIR.parent / "src"))
sys.path.insert(0, str(BENCH_DIR))

DEFAULT_SCORED = BENCH_DIR / "real_ground_truth_sample_scored_mlx_answer_none.xlsx"

BLANK_WORDS = {"blank", "(blank)", "[blank]", "<blank>"}
ILLEGIBLE_WORDS = {"illegible", "(illegible)", "[illegible]", "<illegible>"}


def normalize(value):
    text = re.sub(r"\s+", " ", str(value).strip().strip("\"'")).lower()
    if text in BLANK_WORDS:
        return "<blank>"
    if text in ILLEGIBLE_WORDS:
        return "<illegible>"
    return re.sub(r"^(\d+)\.0$", r"\1", text)


def wilson(hits, n, z=1.96):
    """95% interval for a rate. A field scored on seven rows deserves to
    show the width of its own uncertainty rather than a bare percentage."""
    if n == 0:
        return (0.0, 0.0)
    p = hits / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half) * 100, min(1.0, centre + half) * 100)


def classify(truth, got):
    """Which kind of failure this is -- they cost different things."""
    if truth == got:
        return "correct"
    if got in ILLEGIBLE_WORDS | {"<illegible>"}:
        return "declined to read"
    if truth == "<blank>":
        return "answered an empty field"
    if got == "<blank>":
        return "called a filled field empty"
    if truth.replace(".", "").isdigit() and got.replace(".", "").isdigit():
        if len(got) > len(truth) and truth in got:
            return "ran two lines together"
        return "wrong number"
    return "wrong text"


def table(rows, headers):
    out = ["| " + " | ".join(headers) + " |",
           "|" + "|".join("---" for _ in headers) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(out)


def build(scored_path):
    df = pd.read_excel(scored_path)
    df = df[df.field_key != "participant_id"].copy()
    df["_truth"] = df.ground_truth.map(normalize)
    df["_got"] = df.result.map(normalize)
    df["_hit"] = df._truth == df._got
    df["_why"] = [classify(t, g) for t, g in zip(df._truth, df._got)]

    n, hits = len(df), int(df._hit.sum())
    lo, hi = wilson(hits, n)
    parts = [
        "# Reading accuracy on the hand-checked sample",
        "",
        f"Scored sheet: `{Path(scored_path).name}`  ",
        f"{n} handwritten fields across {df.participant.nunique()} participants, "
        f"every one of them read by a person first.",
        "",
        f"**{hits} of {n} read correctly -- {hits / n:.0%}** (95% CI {lo:.0f}-{hi:.0f}%).",
        "",
        "This is one read per field. The pipeline itself reads every field twice "
        "and flags the two reads against each other, so the number a person "
        "actually has to trust is the accuracy of the fields where both reads "
        "agreed -- measured separately.",
        "",
        "## By field",
        "",
    ]

    rows = []
    for key, g in df.groupby("field_key"):
        h, c = int(g._hit.sum()), len(g)
        a, b = wilson(h, c)
        rows.append((key.replace("_", " "), c, h, f"{h / c:.0%}", f"{a:.0f}-{b:.0f}%"))
    rows.sort(key=lambda r: r[2] / r[1])
    parts.append(table(rows, ["Field", "Scored", "Correct", "Accuracy", "95% CI"]))

    parts += ["", "## By answer type", ""]
    rows = []
    for kind, g in df.groupby("field_kind"):
        h, c = int(g._hit.sum()), len(g)
        a, b = wilson(h, c)
        rows.append((kind, c, h, f"{h / c:.0%}", f"{a:.0f}-{b:.0f}%"))
    rows.sort(key=lambda r: r[2] / r[1])
    parts.append(table(rows, ["Answer type", "Scored", "Correct", "Accuracy", "95% CI"]))

    parts += ["", "## Where the misreads go", "",
              "_A declined read costs a minute of checking. A confident wrong "
              "read enters the study as data. They are counted apart._", ""]
    counts = df[~df._hit]._why.value_counts()
    parts.append(table([(w.capitalize(), c, f"{c / n:.1%}") for w, c in counts.items()],
                       ["Failure", "Fields", "Share of all fields"]))

    blank = df[df._truth == "<blank>"]
    if len(blank):
        answered = int((~blank._got.isin({"<blank>", "<illegible>"})).sum())
        parts += [
            "", "## Fields nobody filled in", "",
            f"{len(blank)} of the {n} scored fields were left blank on the form. "
            f"The reader put an answer in {answered} of them. An unanswered "
            "question recorded as an answer is the one failure that cannot be "
            "caught downstream, because nothing about the value looks wrong.",
        ]
    return "\n".join(parts) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scored", type=Path, default=DEFAULT_SCORED)
    ap.add_argument("--out", type=Path, default=BENCH_DIR / "accuracy_report.md")
    args = ap.parse_args()
    text = build(args.scored)
    args.out.write_text(text)
    print(text)
    print(f"\nWritten to {args.out}")


if __name__ == "__main__":
    main()
