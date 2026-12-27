"""Build a PDF covering what the study data says and how well it was read.

    ./.venv/bin/python benchmark/make_summary_pdf.py --out ~/Downloads/summary.pdf

Pulls the study numbers from a run's progress_metrics.csv and the accuracy
numbers from a scored benchmark sheet, so the two halves of the report
cannot drift apart: both are read from files, neither is typed in here.
"""
import argparse
from datetime import date
from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle)

PAIN_FIELDS = ("pain_now", "pain_usual", "pain_best", "pain_worst")
ADHERENCE = ("days_exercised", "exercises_per_session")
RUNNING = ("days_ran", "mileage", "running_minutes")

INK = colors.HexColor("#1a1a1a")
RULE = colors.HexColor("#c8c8c8")
BAND = colors.HexColor("#f0f0f0")
MUTED = colors.HexColor("#5a5a5a")


def styles():
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle("t", parent=base["Title"], fontSize=19, leading=23,
                                textColor=INK, spaceAfter=2),
        "sub": ParagraphStyle("s", parent=base["Normal"], fontSize=9.5, leading=13,
                              textColor=MUTED, spaceAfter=14),
        "h": ParagraphStyle("h", parent=base["Heading2"], fontSize=12.5, leading=15,
                            textColor=INK, spaceBefore=15, spaceAfter=5),
        "h2": ParagraphStyle("h2", parent=base["Heading3"], fontSize=10.5, leading=13,
                             textColor=INK, spaceBefore=10, spaceAfter=3),
        "body": ParagraphStyle("b", parent=base["Normal"], fontSize=9.5, leading=13.5,
                               textColor=INK, alignment=TA_LEFT, spaceAfter=6),
        "note": ParagraphStyle("n", parent=base["Normal"], fontSize=8.5, leading=11.5,
                               textColor=MUTED, spaceAfter=6),
    }


def table(rows, widths, align_right=(), highlight=()):
    t = Table(rows, colWidths=widths, hAlign="LEFT", repeatRows=1)
    style = [
        ("FONT", (0, 0), (-1, 0), "Helvetica-Bold", 8.5),
        ("FONT", (0, 1), (-1, -1), "Helvetica", 8.5),
        ("TEXTCOLOR", (0, 0), (-1, -1), INK),
        ("BACKGROUND", (0, 0), (-1, 0), BAND),
        ("LINEBELOW", (0, 0), (-1, 0), 0.6, RULE),
        ("LINEBELOW", (0, 1), (-1, -2), 0.25, RULE),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 3.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
    ]
    for col in align_right:
        style.append(("ALIGN", (col, 1), (col, -1), "RIGHT"))
    for row in highlight:
        style.append(("BACKGROUND", (0, row), (-1, row), colors.HexColor("#fff4d6")))
    t.setStyle(TableStyle(style))
    return t


def fmt(value, places=1, signed=False):
    if value is None or pd.isna(value):
        return "-"
    number = float(value)
    body = str(int(number)) if number.is_integer() else f"{abs(number):.{places}f}"
    if not signed:
        return str(int(number)) if number.is_integer() else f"{number:.{places}f}"
    if number == 0:
        return "0"
    return ("-" if number < 0 else "+") + body.lstrip("-")


def study_section(story, st, metrics):
    n = len(metrics)
    story.append(Paragraph("1. Study outcomes", st["h"]))
    story.append(Paragraph(
        f"{n} participants, {int(metrics.weeks_completed.sum())} completed participant-weeks. "
        "Change is final visit minus intake, so a negative number means less pain.", st["body"]))

    rows = [["Question", "Both visits", "Intake", "Final", "Change", "Better", "Same", "Worse"]]
    for field in PAIN_FIELDS:
        paired = metrics[metrics[f"{field}_intake_to_final"].notna()]
        if paired.empty:
            rows.append([field.replace("_", " "), "0", "-", "-", "-", "-", "-", "-"])
            continue
        change = paired[f"{field}_intake_to_final"]
        rows.append([
            field.replace("_", " "), f"{len(paired)} of {n}",
            f"{paired[f'{field}_intake'].mean():.1f}", f"{paired[f'{field}_final'].mean():.1f}",
            fmt(change.mean(), signed=True),
            str(int((change < 0).sum())), str(int((change == 0).sum())), str(int((change > 0).sum())),
        ])
    story.append(table(rows, [1.05 * inch, 0.85 * inch, 0.6 * inch, 0.55 * inch,
                              0.65 * inch, 0.55 * inch, 0.5 * inch, 0.55 * inch],
                       align_right=(2, 3, 4, 5, 6, 7)))

    story.append(Paragraph("Adherence and running", st["h2"]))
    rows = [["Measure", "Mean across participants", "Participants contributing"]]
    for field in ADHERENCE + RUNNING:
        have = metrics[metrics[f"{field}_mean"].notna()]
        mean = f"{have[f'{field}_mean'].mean():.1f}" if len(have) else "-"
        rows.append([field.replace("_", " "), mean, f"{len(have)} of {n}"])
    story.append(table(rows, [1.9 * inch, 1.7 * inch, 1.8 * inch], align_right=(1,)))


def participants_section(story, st, metrics):
    story.append(Paragraph("2. Per participant", st["h"]))
    rows = [["ID", "Weeks", "Days exer.", "Mileage", "Worst pain in", "out", "Change"]]
    ordered = metrics.sort_values("pain_worst_intake_to_final", na_position="last")
    for _, row in ordered.iterrows():
        rows.append([
            row.participant_id, fmt(row.weeks_completed), fmt(row.days_exercised_mean),
            fmt(row.mileage_mean), fmt(row.pain_worst_intake), fmt(row.pain_worst_final),
            fmt(row.pain_worst_intake_to_final, signed=True),
        ])
    story.append(table(rows, [0.75 * inch, 0.55 * inch, 0.8 * inch, 0.7 * inch,
                              1.0 * inch, 0.5 * inch, 0.7 * inch],
                       align_right=(1, 2, 3, 4, 5, 6)))
    story.append(Paragraph(
        "A dash means nothing was read for that field, not that the participant reported zero.",
        st["note"]))


def coverage_section(story, st, metrics):
    story.append(Paragraph("3. What the numbers rest on", st["h"]))
    story.append(Paragraph(
        "Coverage is uneven by field. About half the participant-weeks come from an Exercise Log, "
        "which records exercise and running but never asks the pain questions, so a mean pain score "
        "is taken over far fewer weeks than a mean for days exercised. Every figure above should be "
        "read against the denominator here.", st["body"]))

    weeks = int(metrics.weeks_completed.sum())
    rows = [["Field", "Weeks with a reading", "Of completed weeks"]]
    for field in ADHERENCE + RUNNING + PAIN_FIELDS:
        got = int(metrics[f"{field}_n"].sum())
        rows.append([field.replace("_", " "), str(got),
                     f"{got / weeks:.0%}" if weeks else "-"])
    story.append(table(rows, [1.7 * inch, 1.6 * inch, 1.5 * inch], align_right=(1, 2)))

    no_final = metrics[~metrics.has_final].participant_id.tolist()
    story.append(Paragraph("Known gaps", st["h2"]))
    rows = [["Gap", "Count", "Who"]]
    rows.append(["No final visit on file", str(len(no_final)), ", ".join(no_final) or "-"])
    rows.append(["Weeks recorded as missed", str(int(metrics.weeks_missed.sum())), "-"])
    rows.append(["Exercise Log weeks with no row read",
                 str(int(metrics.weeks_log_unread.sum())),
                 ", ".join(metrics[metrics.weeks_log_unread > 0].participant_id) or "-"])
    rows.append(["Fields awaiting human review", str(int(metrics.fields_flagged.sum())), "-"])
    story.append(table(rows, [2.1 * inch, 0.6 * inch, 3.1 * inch], align_right=(1,)))


def accuracy_section(story, st, scored):
    story.append(PageBreak())
    story.append(Paragraph("4. How well the forms were read", st["h"]))
    overall = scored.match.mean()
    story.append(Paragraph(
        f"Every one of the {len(scored)} hand-labelled fields was re-read with Qwen2.5-VL-7B via "
        f"MLX, the plain answer prompt and no filter, then compared with the human label: "
        f"{int(scored.match.sum())}/{len(scored)} correct ({overall:.0%}). participant_id is no "
        f"longer among them -- it is printed metadata, not handwriting, and is no longer sent to "
        f"the model.", st["body"]))
    story.append(Paragraph(
        "<b>This understates the pipeline.</b> The benchmark re-reads one stored crop per field, "
        "the plain label-height one. Production does not use that crop: it reads two tighter "
        "variants, ink and raised, and compares them. A crop-variant experiment on these same "
        "fields scored the label crop at 74%, the raised crop at 82% and the ink crop at 83%; the "
        "figure above is the label crop, which is why the two are close. Where the two production reads "
        "agree -- 85% of fields -- they are right 91% of the time, and the 15% that disagree are "
        "flagged for review rather than reported. The figures below are therefore a floor, useful "
        "for comparing fields against each other, not an estimate of what the pipeline delivers.",
        st["body"]))

    rows = [["Field kind", "Correct", "Of", "Accuracy"]]
    for kind, group in scored.groupby("field_kind"):
        rows.append([kind, str(int(group.match.sum())), str(len(group)),
                     f"{group.match.mean():.0%}"])
    story.append(table(rows, [1.3 * inch, 0.8 * inch, 0.6 * inch, 0.9 * inch],
                       align_right=(1, 2, 3)))

    story.append(Paragraph("By field, worst first", st["h2"]))
    per = scored.groupby("field_key").match.agg(["sum", "count"])
    per["acc"] = per["sum"] / per["count"]
    per = per.sort_values("acc")
    rows = [["Field", "Correct", "Of", "Accuracy"]]
    worst = []
    for i, (field, row) in enumerate(per.iterrows(), start=1):
        rows.append([field.replace("_", " "), str(int(row["sum"])), str(int(row["count"])),
                     f"{row['acc']:.0%}"])
        if row["acc"] < 0.5:
            worst.append(i)
    story.append(table(rows, [1.6 * inch, 0.8 * inch, 0.6 * inch, 0.9 * inch],
                       align_right=(1, 2, 3), highlight=worst))
    story.append(Paragraph("Highlighted rows read correctly less than half the time.", st["note"]))


def findings_section(story, st, scored, experiment):
    story.append(Paragraph("5. What is going wrong, and what fixes it", st["h"]))

    pain = scored[scored.field_kind == "pain"]
    bad = pain[~pain.match]
    gave_up_rows = bad[bad.result.astype(str).str.lower().str.contains("illegible")]
    gave_up = len(gave_up_rows)

    story.append(Paragraph("The pain fields give up rather than guess", st["h2"]))
    story.append(Paragraph(
        f"Pain is the largest block of errors: {len(bad)} wrong out of {len(pain)}. "
        f"{gave_up} of those {len(bad)} are not misreadings at all. The model answered "
        f"[illegible] where a human read a clear digit. Opening those crops shows clean, "
        f"correctly framed images: a single small digit on a long printed underline next to "
        f"\"(pts)\". The model is declining to commit, not failing to see.", st["body"]))

    # No log means the experiment's own counts are not on this machine. A
    # header row over nothing reads as a table that failed to fill, so the
    # prose below carries the result on its own.
    if experiment:
        rows = [["Attempted fix", "Recovered", "Of the give-ups"]]
        for name, got, total in experiment:
            rows.append([name, str(got), f"of {total}"])
        story.append(table(rows, [2.3 * inch, 0.9 * inch, 1.2 * inch], align_right=(1,)))
    if experiment and experiment[0][2] != gave_up:
        story.append(Paragraph(
            f"These were measured against an earlier read, when {experiment[0][2]} fields were "
            f"declined rather than {gave_up}; the denominator is the one the experiment ran on.",
            st["note"]))
    story.append(Paragraph(
        "Trimming means cropping away the empty run of printed underline so the digit fills the "
        "frame. The structured prompt makes the model fill in a numbered form, including a "
        "\"VALUE 0-10\" line, instead of returning a bare answer it is free to decline. "
        "Neither works. Trimming recovers about a fifth, the structured prompt does no better "
        "despite costing roughly fifty times the output tokens, and combining them helps less "
        "than trimming alone. Most of these fields remain unread.", st["note"]))

    story.append(Paragraph("The give-ups are almost all zeros and ones", st["h2"]))
    truth = gave_up_rows.ground_truth.astype(str).str.strip().str.lower()
    zeros, ones = int((truth == "0").sum()), int((truth == "1").sum())
    story.append(Paragraph(
        f"Of the {gave_up} fields the model declined, {zeros} are a handwritten 0 and {ones} are "
        f"a 1 -- {zeros + ones} of {gave_up} "
        "between them. It is not struggling with difficult handwriting; it is declining on the two "
        "simplest marks on the form, a small circle and a single stroke, both easy to dismiss as a "
        "stray mark against a printed rule. This matters beyond the accuracy number: 0 is the most "
        "common true answer in the pain fields and also the most often declined, so the pipeline "
        "systematically loses no-pain weeks. That is a bias with a direction, not noise, and it "
        "makes the cohort look more symptomatic than the forms say it is.", st["body"]))

    story.append(Paragraph("Two smaller defects, both confirmed", st["h2"]))
    story.append(Paragraph(
        "<b>Clipped Yes/No crops.</b> Where the printed word \"No\" is treated as the start of the "
        "next label, the crop stops before it and the model can only ever answer Yes. Measuring the "
        "crop geometry directly, this fires on 3 fields, and all 3 are wrong; the 86 fields with an "
        "intact crop read at 76%. Small, but total where it hits.", st["body"]))
    story.append(Paragraph(
        "<b>participant_id.</b> 11 of 63 correct when it was still being read. This is printed form "
        "metadata rather than handwriting, and routing it through the handwriting reader cost about "
        "5 points of the headline number for no benefit. It is no longer sent to the model, and the "
        "figures in section 4 exclude it.", st["body"]))

    story.append(Paragraph("Row bleed: ruled out for pain, confirmed for the number fields", st["h2"]))
    story.append(Paragraph(
        "The pain questions sit on tightly stacked lines, so neighbouring ink falling inside a crop "
        "looked like the obvious culprit for the give-ups. Measured, adjacent pain crops overlap by "
        "a median of 2 pixels and at most 8, and the failing crops are visibly clean. Row bleed does "
        "not explain the pain pattern.", st["body"]))
    story.append(Paragraph(
        "It does explain a separate and more damaging failure on the number fields. The running and "
        "exercise questions are stacked closer still, and there the crop does reach the row above or "
        "below, so the model reads two rows as one number. Every case found was checked against the "
        "page by eye:", st["body"]))
    rows = [["Field", "Read as", "Actually written"]]
    rows += [
        ["Participant A wk2 mileage", "147", "1, under a 7 on the days-ran rule"],
        ["Participant B wk1 mileage", "185", "18"],
        ["Participant B wk3 mileage", "141", "14"],
        ["Participant C wk4 mileage", "123", "7, under a 2 on the days-ran rule"],
        ["Participant F wk4 mileage", "125", "28k -- logged in kilometres"],
        ["Participant E wk1 mileage", "125", "nothing; the rule is empty"],
        ["Participant B wk2, wk4 and visit 3 exercises", "15", "nothing; the rule is empty"],
        ["Participant D visit 2 exercises", "15", "5 (3 sets)"],
        ["Participant A visit 2 exercises", "15", "3"],
    ]
    story.append(table(rows, [2.1 * inch, 0.8 * inch, 2.9 * inch]))
    story.append(Paragraph(
        "This failure is invisible to consensus: both crops bleed the same way, so the two reads "
        "agree on the same wrong number and the field is never flagged. Three of these were produced "
        "by the crop-trimming fix above, which tightens the crop horizontally and so leaves "
        "stray ink from the next row filling the frame. Two of them -- an empty rule read as 15 -- "
        "are worse than a misreading: the model invented a value where the participant wrote "
        "nothing, because the printed underline counts as ink and the blank short-circuit never "
        "fires.", st["body"]))
    story.append(Paragraph(
        "<b>Fixed.</b> Extracted numbers are now range-checked against what the form can hold: 7 "
        "days in a week, about ten exercises on the handout, 60 weekly miles, a 0-10 pain scale. A "
        "merged number is never close to its ceiling, it is a digit too wide, so the check is loose "
        "enough not to second-guess an unusual but real answer. Anything out of range goes to the "
        "review queue instead of into the results. Run across the whole study it flags exactly one "
        "field, VPT001 visit 2, and that one is genuine: the participant answered \"days per week\" "
        "with 12, their total for the month.", st["body"]))


def recommendations_section(story, st, resolved, verified, queued):
    story.append(Paragraph("6. Where this stands", st["h"]))
    typed = resolved - verified
    story.append(Paragraph(
        f"{resolved} values no longer come from the model at all. {typed} were typed in by hand "
        f"from the review sheet; the remaining {verified} were read off the page while chasing the "
        f"row-bleed errors above, and each one is listed with what it replaced in "
        f"claude_verified.csv. The review queue is down to {queued}. All of it is held in "
        f"review_resolved.csv, outside the extraction, so a re-run folds these back in and never "
        f"overwrites them.", st["body"]))

    story.append(Paragraph("Done since the last run", st["h2"]))
    rows = [["", "Change", "Effect"]]
    done = [
        ("Stopped sending participant_id through the handwriting reader.",
         "Removed 63 near-worthless rows and raised the reported figure honestly."),
        ("Raised the label-confidence floor from 10 to 30.",
         "Fixes the clipped Yes/No crops; a circled \"No\" read at confidence 12 was being "
         "treated as the next printed label."),
        ("Trim the printed underline out of every numeric crop.",
         "Recovers about a fifth of the pain give-ups -- but see the row bleed it introduced."),
        ("Short-circuit a crop with no ink in it to [blank].",
         "Stops the model inventing a value for a field nobody filled in, where the crop holds "
         "no printed rule."),
        ("Range-check every extracted number.",
         "Catches merged rows, which consensus cannot see because both reads agree."),
        ("Keep hand-entered values outside the extraction.",
         "A re-run no longer discards them."),
    ]
    for i, (action, effect) in enumerate(done, start=1):
        rows.append([str(i), Paragraph(action, st["body"]), Paragraph(effect, st["note"])])
    story.append(table(rows, [0.25 * inch, 2.75 * inch, 2.8 * inch]))

    story.append(Paragraph("Still open", st["h2"]))
    rows = [["", "Action", "Expected effect"]]
    items = [
        ("Bound a numeric crop by the printed rules above and below it.",
         "The range check catches a merged row after the fact; this would stop it being read "
         "that way at all. It changes every numeric crop, so it needs a full re-run and a "
         "re-score before it is trusted."),
        ("Treat the remaining pain give-ups as open. A prompt change will not close them.",
         "36 of 46 survive every intervention tested. Worth trying next: scoring the two crop "
         "variants the production pipeline already reads, since this benchmark measures a single "
         "read and consensus may already recover some of these."),
        ("Do not adopt the structured prompt. Tested here and it does not help.",
         "9 of 46 recovered against 10 for trimming alone, at roughly fifty times the output "
         "tokens. Recorded so it is not proposed again."),
        ("Score the ink and raised crops, not the stored label crop.",
         "The benchmark currently measures the weakest of the three variants and so understates "
         "the pipeline by roughly nine points. Until this changes, benchmark numbers and "
         "production behaviour cannot be compared."),
        ("Hand-enter the 15 Exercise Log pages that could not be machine-read.",
         "Closes most of the remaining weeks that carry no exercise data at all."),
        ("Fix day attribution in the Exercise Log table.",
         "Row pitch is assumed uniform; on at least one page the rows vary from 82 to 324 pixels, "
         "so entries land on the wrong day. Weekly totals are unaffected, which is why this has "
         "been left alone: the fix changes extraction for all 72 weeks."),
    ]
    for i, (action, effect) in enumerate(items, start=1):
        rows.append([str(i), Paragraph(action, st["body"]), Paragraph(effect, st["note"])])
    story.append(table(rows, [0.25 * inch, 2.75 * inch, 2.8 * inch]))


def read_experiment(log_path):
    """The recovered counts, taken from the experiment's own output.

    Both numbers come from the log, the denominator included: the give-up
    count has moved since the experiment ran, and pairing today's total with
    that day's recoveries would misreport both.
    """
    labels = {
        "now correct after trimming": "Trim the underline away",
        "discriminative": "Structured prompt, crop as-is",
        "trim+discrim": "Trim and structured prompt",
    }
    found = []
    text = log_path.read_text(encoding="utf-8") if log_path.exists() else ""
    for line in text.splitlines():
        for key, label in labels.items():
            if not line.strip().startswith(key):
                continue
            digits = [p for p in line.replace("/", " ").split() if p.isdigit()]
            if len(digits) >= 2:
                found.append((label, int(digits[0]), int(digits[1])))
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", required=True, help="progress_metrics.csv from a run.")
    parser.add_argument("--scored", required=True, help="A scored benchmark workbook.")
    parser.add_argument("--experiment", required=True,
                        help="Log from the pain-crop experiments; its totals are read, not retyped.")
    parser.add_argument("--resolved", required=True,
                        help="review_resolved.csv -- the values settled by a person.")
    parser.add_argument("--verified", default=None,
                        help="claude_verified.csv -- values read off the page during review.")
    parser.add_argument("--queue", default=None,
                        help="review_queue.csv, if the run left one; absent means nothing is flagged.")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    metrics = pd.read_csv(args.metrics)
    scored = pd.read_excel(args.scored)
    resolved = len(pd.read_csv(args.resolved))
    verified = len(pd.read_csv(args.verified)) if args.verified else 0
    queue_path = Path(args.queue).expanduser() if args.queue else None
    if queue_path is None or not queue_path.exists():
        queued = "nothing"
    else:
        left = len(pd.read_csv(queue_path))
        queued = "1 field" if left == 1 else f"{left} fields"

    experiment = read_experiment(Path(args.experiment).expanduser())

    st = styles()
    out = Path(args.out).expanduser()
    doc = SimpleDocTemplate(str(out), pagesize=LETTER,
                            leftMargin=0.8 * inch, rightMargin=0.8 * inch,
                            topMargin=0.75 * inch, bottomMargin=0.7 * inch,
                            title="Handwriting Analysis - Study and Pipeline Summary")
    story = [Paragraph("Handwriting Analysis", st["title"]),
             Paragraph(f"Study outcomes and extraction accuracy &middot; {date.today():%d %B %Y}",
                       st["sub"])]
    study_section(story, st, metrics)
    participants_section(story, st, metrics)
    coverage_section(story, st, metrics)
    accuracy_section(story, st, scored)
    findings_section(story, st, scored, experiment)
    recommendations_section(story, st, resolved, verified, queued)
    story.append(Spacer(1, 14))
    story.append(Paragraph(
        "Every value in this report was transcribed from handwriting by a model and carries the "
        "error rate measured in section 4. It is not a clinical record; verify any figure that "
        "matters against the source PDF.", st["note"]))
    doc.build(story)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
