#!/usr/bin/env python
import argparse
import os
import sys
from pathlib import Path

import pandas as pd
from review_entry import RESOLVED_NAME

sys.path.insert(0, str(Path(__file__).resolve().parent))

from analyze_participant import analyze_participant, discover_participants
from field_extraction import load_keywords
import plausibility
from report_generation import render_participant_report

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_ENV_VARS = {"mlx": "MLX_MODEL_NAME", "vlm": "VLM_MODEL_NAME"}


def default_engine():
    """mlx needs Apple Silicon and the mlx-vlm package; anywhere else the
    transformers-based 3B is the default."""
    import importlib.util
    import platform

    if platform.system() == "Darwin" and platform.machine() == "arm64" and importlib.util.find_spec("mlx_vlm"):
        return "mlx"
    return "vlm"


def _week_text(week):
    """A week number the review queue can be filtered on.

    The CRF and exit-survey rows carry no week, and one blank in the
    column was enough for pandas to write every other week as "2.0".
    """
    return "" if week is None else str(int(week))


def build_weekly_rows(result):
    rows = []
    for wk in result["weeks"]:
        row = {"participant_id": result["participant_id"], "week": wk["week"], "status": wk["status"]}
        if wk["status"] == "completed":
            f = dict(wk["fields"])
            f.pop("participant_id", None)
            f["exercise_types"] = "; ".join(f.get("exercise_types") or [])
            f["cues_list"] = "; ".join(f.get("cues_list") or [])
            row.update(f)
            flagged = [r["field"] for r in result.get("review", [])
                       if r["form"] == "weekly" and r["week"] == wk["week"]]
            row["needs_review"] = "; ".join(flagged)
        rows.append(row)
    return rows


def build_log_rows(result):
    """One row per Exercise Log day, so the weekly totals can be checked
    against the cells they were read from."""
    rows = []
    for wk in result["weeks"]:
        for day in wk.get("log_days") or []:
            rows.append({"participant_id": result["participant_id"], "week": wk["week"], **day})
    return rows


def build_visit_rows(result):
    """One row per non-weekly visit, so a change from intake to final can be
    computed from a CSV instead of re-reading the markdown reports, which
    are the only place these values have been written until now."""
    entries = []
    if result["intake"]:
        entries.append(("intake", result["intake"]))
    entries += [("intermediate", e) for e in result["intermediate_visits"]]
    if result["final"]:
        entries.append(("final", result["final"]))
    if result["exit"]:
        entries.append(("exit", result["exit"]))

    rows = []
    for visit_type, entry in entries:
        fields = dict(entry["fields"])
        fields.pop("participant_id", None)
        form = "exit survey" if visit_type == "exit" else f"CRF visit {entry['visit']}"
        flagged = [r["field"] for r in result.get("review", []) if r["form"] == form]
        rows.append({
            "participant_id": result["participant_id"],
            "visit_type": visit_type,
            "visit": _week_text(entry.get("visit")),
            "source": entry["file"],
            **fields,
            "needs_review": "; ".join(flagged),
        })
    return rows


def write_or_clear(rows, path):
    """Write the rows, or delete the file when there are none.

    Leaving the previous run's file behind is worse than having no file:
    it reports work still outstanding that has since been done, and
    nothing about it looks stale.
    """
    if rows:
        pd.DataFrame(rows).to_csv(path, index=False)
    elif path.exists():
        path.unlink()
    return len(rows)


def load_resolved(out_dir):
    """Values typed by hand for fields the reader could not settle on.

    Kept in review_resolved.csv rather than in summary.csv, which this
    script rewrites on every run and would otherwise erase them.
    """
    from review_entry import RESOLVED_NAME, week_key

    path = Path(out_dir) / RESOLVED_NAME
    if not path.exists():
        return {}
    frame = pd.read_csv(path)
    return {(str(r.participant_id), str(r.form), week_key(r.week), str(r.field)): str(r.value)
            for r in frame.itertuples()}


def apply_resolved(result, resolved):
    """Overwrite what the model read with what a person typed, and take the
    field off the review list -- it has been looked at, which is the whole
    point of the queue."""
    from review_entry import week_key

    pid = result["participant_id"]
    used = set()

    def put(fields, form, week):
        for key, value in list(resolved.items()):
            if key[0] != pid or key[1] != form or key[2] != week_key(week):
                continue
            fields[key[3]] = value
            used.add(key)

    for wk in result["weeks"]:
        if wk["status"] == "completed":
            put(wk["fields"], "weekly", wk["week"])

    entries = [("intake", result["intake"]), ("final", result["final"]), ("exit", result["exit"])]
    entries += [("intermediate", e) for e in result["intermediate_visits"]]
    for kind, entry in entries:
        if not entry:
            continue
        form = "exit survey" if kind == "exit" else f"CRF visit {entry['visit']}"
        put(entry["fields"], form, None)

    result["review"] = [
        r for r in result["review"]
        if (pid, str(r["form"]), week_key(r.get("week")), str(r["field"])) not in used
    ]
    return len(used)


def queue_implausible(result, resolved):
    """Flag answers that are outside what the form can hold.

    A misread both passes share -- two stacked answer lines run together
    into one number -- never disagrees, so consensus never flags it; the
    range is the only thing left that can. Fields somebody has already typed are skipped:
    they have been looked at, which is what the queue is for.
    """
    from review_entry import week_key

    pid = result["participant_id"]
    found = []

    def scan(fields, form, week, source):
        for field, detail in plausibility.check(fields):
            if (pid, form, week_key(week), field) in resolved:
                continue
            found.append({
                "source": source, "form": form, "week": week, "field": field,
                "label": "", "value": fields[field], "status": "implausible",
                "readings": detail, "crop": "",
            })

    for wk in result["weeks"]:
        if wk["status"] == "completed":
            scan(wk["fields"], "weekly", wk["week"], ", ".join(f.name for f in wk.get("files") or []))

    entries = [result["intake"], result["final"], result["exit"]] + result["intermediate_visits"]
    for entry in entries:
        if not entry:
            continue
        form = "exit survey" if entry is result["exit"] else f"CRF visit {entry['visit']}"
        scan(entry["fields"], form, None, entry.get("file", ""))

    already = {(r["form"], week_key(r.get("week")), r["field"]) for r in result["review"]}
    fresh = [r for r in found if (r["form"], week_key(r["week"]), r["field"]) not in already]
    result["review"].extend(fresh)
    return len(fresh)


def main():
    parser = argparse.ArgumentParser(description="OCR and analyze every participant folder under --base-dir.")
    parser.add_argument("--base-dir", default=str(PROJECT_ROOT / "sample_usb"),
                         help="Folder containing VPT001, VPT002, ... subfolders (a USB mount point, or sample_usb).")
    parser.add_argument("--out-dir", default=str(PROJECT_ROOT / "outputs"), help="Where reports/CSVs/OCR cache are written.")
    parser.add_argument("--keywords-file", default=str(PROJECT_ROOT / "config" / "keywords.txt"))
    parser.add_argument("--model", default=None, help="Override the handwriting VLM, e.g. Qwen/Qwen2.5-VL-7B-Instruct.")
    parser.add_argument("--engine", choices=("mlx", "vlm"), default=default_engine(),
                         help="Handwriting reading engine: 'mlx' (Qwen2.5-VL-7B 4-bit, Apple Silicon; default there), "
                              "or 'vlm' (Qwen2.5-VL-3B via transformers; default elsewhere).")
    parser.add_argument("--passes", type=int, default=2,
                         help="Read each page this many times, at different sizes, and flag fields whose "
                              "readings disagree for review. 1 = single read, every field flagged.")
    parser.add_argument("--no-vlm", action="store_true", help="Skip the handwriting model: only render pages and sort files, read nothing.")
    parser.add_argument("--force", action="store_true", help="Ignore the OCR cache and re-run OCR on every PDF.")
    parser.add_argument("--participants", nargs="*", default=None, help="Only process these participant IDs, e.g. VPT001 VPT002.")
    args = parser.parse_args()

    if args.model:
        # ocr_pipeline is already imported (via analyze_participant) and read
        # its model names from the environment at import time, so setting the
        # env var alone would be too late -- set the module attribute too.
        import ocr_pipeline

        os.environ[MODEL_ENV_VARS[args.engine]] = args.model
        setattr(ocr_pipeline, MODEL_ENV_VARS[args.engine], args.model)

    base_dir = Path(args.base_dir)
    out_dir = Path(args.out_dir)
    reports_dir = out_dir / "reports"
    image_dir = out_dir / "rendered_pages"
    ocr_cache_dir = out_dir / "ocr_cache"
    for d in (out_dir, reports_dir, image_dir, ocr_cache_dir):
        d.mkdir(parents=True, exist_ok=True)

    keywords = load_keywords(args.keywords_file)
    participants = discover_participants(base_dir)
    if args.participants:
        wanted = set(args.participants)
        participants = [p for p in participants if p.name in wanted]

    if not participants:
        print(f"No VPT participant folders found under: {base_dir}")
        return

    print(f"Base folder : {base_dir}")
    print(f"Participants: {[p.name for p in participants]}")
    print(f"Keywords    : {keywords or '(none configured yet)'}")
    from ocr_pipeline import _engine_model_name

    print(f"Engine      : {'disabled' if args.no_vlm else args.engine}")
    print(f"Handwriting model : {'disabled' if args.no_vlm else _engine_model_name(args.engine)}")
    if not args.no_vlm:
        print(f"Passes      : {args.passes}")
    print()

    all_rows = []
    all_log_rows = []
    all_unread_logs = []
    all_keyword_hits = []
    all_unmatched = []
    all_review = []
    all_visits = []
    resolved = load_resolved(out_dir)
    resolved_used = 0
    implausible_found = 0
    for pdir in participants:
        print(f"Analyzing {pdir.name} ...")
        result = analyze_participant(
            pdir, image_dir=image_dir, ocr_cache_dir=ocr_cache_dir,
            keywords=keywords, use_vlm=not args.no_vlm, force=args.force, engine=args.engine, passes=args.passes,
        )
        resolved_used += apply_resolved(result, resolved)
        implausible_found += queue_implausible(result, resolved)
        report_md = render_participant_report(result, keywords_configured=bool(keywords))
        (reports_dir / f"{pdir.name}_report.md").write_text(report_md, encoding="utf-8")

        all_rows.extend(build_weekly_rows(result))
        all_log_rows.extend(build_log_rows(result))
        all_visits.extend(build_visit_rows(result))
        all_unread_logs.extend({"participant_id": pdir.name, **u} for u in result.get("unread_logs", []))
        for hit in result["keyword_hits"]:
            all_keyword_hits.append({"participant_id": pdir.name, **hit})
        for f in result["unmatched_files"]:
            name, _, why = f.partition(" -- ")
            all_unmatched.append({"participant_id": pdir.name, "file": name, "reason": why})
        all_review.extend({"participant_id": pdir.name, **r, "week": _week_text(r.get("week"))}
                          for r in result["review"])
        if result["unmatched_files"]:
            print(f"  {len(result['unmatched_files'])} file(s) set aside -- see report or unmatched_files.csv")

    summary_df = pd.DataFrame(all_rows)
    summary_path = out_dir / "summary.csv"
    summary_df.to_csv(summary_path, index=False)

    write_or_clear(all_log_rows, out_dir / "exercise_log_days.csv")
    write_or_clear(all_visits, out_dir / "visits.csv")
    write_or_clear(all_unread_logs, out_dir / "unread_logs.csv")
    write_or_clear(all_keyword_hits, out_dir / "keyword_hits.csv")
    write_or_clear(all_unmatched, out_dir / "unmatched_files.csv")
    write_or_clear(all_review, out_dir / "review_queue.csv")

    print()
    if resolved:
        print(f"Hand-typed values folded in: {resolved_used} of {len(resolved)} in {RESOLVED_NAME}")
    print(f"Reports written to : {reports_dir}")
    print(f"Weekly summary CSV : {summary_path}  ({len(summary_df)} rows)")
    if all_log_rows:
        print(f"Exercise log CSV   : {out_dir / 'exercise_log_days.csv'}  ({len(all_log_rows)} day rows)")
    if all_unread_logs:
        print(f"Logs to type by hand: {out_dir / 'unread_logs.csv'}  ({len(all_unread_logs)} pages)")
    if all_keyword_hits:
        print(f"Keyword hits CSV   : {out_dir / 'keyword_hits.csv'}  ({len(all_keyword_hits)} hits)")
    if all_review:
        print(f"Review queue CSV   : {out_dir / 'review_queue.csv'}  ({len(all_review)} fields to verify)")
    else:
        print("Review queue       : empty -- every flagged field has been checked")
    if all_unmatched:
        print(f"Unmatched files CSV: {out_dir / 'unmatched_files.csv'}  ({len(all_unmatched)} files set aside)")


if __name__ == "__main__":
    main()
