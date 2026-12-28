"""Final project report: how the forms are read, how well, and what the study data says.

    ./.venv/bin/python benchmark/final_report.py --out-dir outputs_real_rerun \
        --scored benchmark/real_ground_truth_sample_scored_page_v3.xlsx \
        --baseline benchmark/real_ground_truth_sample_scored_mlx_answer_none.xlsx \
        --pdf ~/Downloads/Handwriting_Final_Report.pdf

Every number is read from a file: the study figures from the run's
progress_metrics.csv, the accuracy figures from the scored sheets.
"""
import argparse
import json
import sys
from datetime import date
from pathlib import Path

import pandas as pd
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.units import inch
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer

BENCH_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BENCH_DIR))
sys.path.insert(0, str(BENCH_DIR.parent / "src"))

from accuracy_report import classify, normalize, wilson  # noqa: E402
from make_summary_pdf import (coverage_section, participants_section, study_section,  # noqa: E402
                              styles, table)


def scored_frame(path):
    df = pd.read_excel(path)
    df = df[df.field_key != "participant_id"].copy()
    df["_truth"] = df.ground_truth.map(normalize)
    df["_got"] = df.result.map(normalize)
    df["hit"] = df._truth == df._got
    df["why"] = [classify(t, g) for t, g in zip(df._truth, df._got)]
    return df


def rate(hits, n):
    lo, hi = wilson(hits, n)
    return f"{hits / n:.0%}", f"{lo:.0f}-{hi:.0f}%"


def method_section(story, st):
    story.append(Paragraph("1. How the forms are read", st["h"]))
    story.append(Paragraph(
        "Each page of every form file is shown to a vision-language model (Qwen2.5-VL-7B, 4-bit, run "
        "locally on the laptop, so no participant data leaves the machine). There is no OCR or "
        "PDF-to-text step: the model reads the handwriting off the page image directly. A PDF page is "
        "drawn as an image because the model takes images; nothing is converted to text first.",
        st["body"]))
    story.append(Paragraph(
        "A first short call says what the page is (session form, CRF visit, exit survey, Exercise Log, "
        "or something else) and which way up it is, so sideways scans are turned before reading. The "
        "page is then asked only the questions printed on it, and the model answers them all in one "
        "JSON reply. Exercise Log pages are read row by row and summed into weekly totals; many logs "
        "run the table over two pages (Day 1-4, then Day 5-7), and a page the first log prompt returns "
        "nothing for is asked again for whatever day rows it holds. Walking and hiking written in the "
        "running column are not counted as running. Values a person has already checked by hand (review_resolved.csv) always override "
        "the model.", st["body"]))
    story.append(Paragraph(
        "This replaced an earlier design where Tesseract OCR found each printed question, the answer "
        "area beside it was cropped, and the model read each crop separately. Removing that stage "
        "removes a place where OCR misreads silently lost fields, and cuts the number of model calls.",
        st["body"]))


def accuracy_section(story, st, new, old):
    story.append(Paragraph("2. How well it reads", st["h"]))
    keys = ["pdf", "page", "field_key"]
    both = new.merge(old[keys + ["hit"]], on=keys, suffixes=("", "_old"))
    n = len(both)
    h_new, h_old = int(both.hit.sum()), int(both.hit_old.sum())
    story.append(Paragraph(
        f"Scored against {n} handwritten fields that a person read off the forms first, across "
        f"{new.participant.nunique()} participants. One read per field, same fields for both readers.",
        st["body"]))
    rows = [["", "Old: OCR + crops", "New: whole page", "95% CI (new)"]]
    a, _ = rate(h_old, n)
    b, ci = rate(h_new, n)
    rows.append(["All fields", f"{a} ({h_old}/{n})", f"{b} ({h_new}/{n})", ci])
    for kind in ("number", "pain", "yesno", "text"):
        g = both[both.field_kind == kind]
        if g.empty:
            continue
        a, _ = rate(int(g.hit_old.sum()), len(g))
        b, ci = rate(int(g.hit.sum()), len(g))
        rows.append([{"yesno": "Yes/No"}.get(kind, kind.capitalize()), a, b, ci])
    story.append(table(rows, [1.3 * inch, 1.4 * inch, 1.4 * inch, 1.2 * inch], align_right=(1, 2, 3)))

    story.append(Paragraph("Where the remaining errors go", st["h2"]))
    counts = new[~new.hit].why.value_counts()
    rows = [["Failure", "Fields", "Share"]]
    rows += [[w.capitalize(), str(c), f"{c / len(new):.1%}"] for w, c in counts.items()]
    story.append(table(rows, [2.4 * inch, 0.8 * inch, 0.8 * inch], align_right=(1, 2)))
    pain = new[new.field_kind == "pain"]
    declined_old = int((old[old.field_kind == "pain"]._got == "<illegible>").sum())
    declined_new = int((pain._got == "<illegible>").sum())
    story.append(Paragraph(
        f"The old reader declined {declined_old} pain fields, almost all of them handwritten 0s and 1s, "
        f"which made the cohort look more symptomatic than the forms say. The new reader declines "
        f"{declined_new}.", st["body"]))


LOG_KEYS = ("days_exercised", "exercises_per_session", "days_ran", "mileage")


def log_key_in_run(out_dir, key_path):
    """(hits, total) for the hand-checked log key, scored on the rows the run
    itself read and kept in its cache rather than on a separate read."""
    import exercise_log
    rows = {}
    for f in (Path(out_dir) / "ocr_cache").glob("*.json"):
        for page in json.loads(f.read_text())["pages"]:
            rows[page["image_path"].split("rendered_pages/")[-1]] = page.get("log_days") or []
    hits = total = 0
    for entry in json.loads(Path(key_path).read_text())["pages"]:
        got = exercise_log.summarize(rows.get(entry["image"]) or []) if rows.get(entry["image"]) else {}
        want = entry["summary"]
        if not want:
            hits, total = hits + (not got), total + 1
            continue
        hits += sum(got.get(k) == want.get(k) for k in LOG_KEYS)
        total += len(LOG_KEYS)
    return hits, total


def limitations_section(story, st, new, log_scores, run_hits, run_total):
    story.append(Paragraph("3. Known limitations", st["h"]))
    if (run_hits, run_total) == (log_scores["hits"], log_scores["total"]):
        log_match = (f"{run_hits} of {run_total} match, both when the pages are read on their own and on the "
                     "rows the study run kept.")
    else:
        log_match = (f"{log_scores['hits']} of {log_scores['total']} match when the pages are read on their own, "
                     f"{run_hits} of {run_total} on the rows the study run kept.")
    log_note = ("Weekly totals (days exercised, exercises per session, days ran, mileage) were checked by hand "
                f"on {log_scores['pages']} log pages, typed, handwritten, sideways and a directions page: "
                f"{log_match} Rows are sometimes read one line "
                "off, and an empty \"number of exercises\" cell is sometimes filled by counting the exercise "
                "types listed beside it; totals mostly survive, but a single day's entry should not be trusted "
                "alone. The page-type and rotation call has no ground truth beyond these pages.")
    blank_yn = new[(new._truth == "<blank>") & (new.field_kind == "yesno")]
    answered = int((~blank_yn._got.isin({"<blank>", "<illegible>"})).sum())
    items = [
        ("Unanswered Yes/No questions get an answer.",
         f"Of {len(blank_yn)} Yes/No questions left blank on the hand-checked forms, the reader "
         f"recorded an answer for {answered}. Nothing about such a value looks wrong, so it cannot be "
         f"caught downstream. Yes/No results should be read with this in mind, or blanks checked by hand."),
        ("Free text is the weakest kind.",
         "Most misses are tester initials (\"ssh\" read as \"ssl\") and small spacing or punctuation "
         "differences; meaning is usually kept."),
        ("Exercise Log reading is checked on a small sample only.",
         log_note),
        ("Running minutes are mostly missing.",
         "Participants write distance, not duration, on the Exercise Log. This is the form, not the reader."),
        ("Accuracy was measured on single reads.",
         "The final run reads each page once (a second read doubles a ~5 hour run). Fields the model "
         "could not read go to the review queue; agreement between two reads is not available."),
    ]
    rows = [["", "Limitation", "Detail"]]
    for i, (what, detail) in enumerate(items, 1):
        rows.append([str(i), Paragraph(what, st["body"]), Paragraph(detail, st["note"])])
    story.append(table(rows, [0.25 * inch, 2.2 * inch, 3.6 * inch]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--scored", required=True)
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--pdf", required=True)
    ap.add_argument("--log-scores", default=str(BENCH_DIR / "log_scores.json"))
    ap.add_argument("--log-key", default=str(BENCH_DIR / "log_ground_truth.json"))
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    metrics = pd.read_csv(out_dir / "progress_metrics.csv")
    new, old = scored_frame(args.scored), scored_frame(args.baseline)

    st = styles()
    story = [Paragraph("Handwritten form reading: final report", st["title"]),
             Paragraph(f"Virtual PT study, {len(metrics)} participants · {date.today():%B %d, %Y}", st["sub"])]
    method_section(story, st)
    accuracy_section(story, st, new, old)
    run_hits, run_total = log_key_in_run(out_dir, args.log_key)
    limitations_section(story, st, new, json.loads(Path(args.log_scores).read_text()), run_hits, run_total)
    story.append(PageBreak())
    study_section(story, st, metrics)
    participants_section(story, st, metrics)
    coverage_section(story, st, metrics)
    # make_summary_pdf numbers its sections 1-3; here they follow the method ones.
    for flow in story:
        if isinstance(flow, Paragraph) and flow.style.name == "h":
            text = flow.text
            for old_n, new_n in (("1. Study", "4. Study"), ("2. Per", "5. Per"), ("3. What the", "6. What the")):
                if text.startswith(old_n):
                    flow.__init__(new_n + text[len(old_n):], flow.style)
    SimpleDocTemplate(str(Path(args.pdf).expanduser()), pagesize=LETTER, leftMargin=0.8 * inch,
                      rightMargin=0.8 * inch, topMargin=0.7 * inch, bottomMargin=0.7 * inch,
                      title="Handwritten form reading: final report").build(story)
    print(args.pdf)


if __name__ == "__main__":
    main()
