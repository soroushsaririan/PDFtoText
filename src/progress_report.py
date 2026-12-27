"""Summarise the extracted CSVs per participant and across the study.

    ./.venv/bin/python src/progress_report.py --out-dir outputs_real_final

Reads what a run has already written -- summary.csv (one row per
participant week), visits.csv (intake / intermediate / final / exit),
unread_logs.csv and review_queue.csv -- and writes:

    progress/VPTxxx_progress.md   one per participant
    progress_metrics.csv          the same numbers, machine-readable
    study_progress.md             the cohort view

No handwriting model is loaded. Every value here was read off the forms by
an earlier run, so this re-runs in seconds after any change and costs
nothing to repeat.

Half the study's participant-weeks come from an Exercise Log rather than a
session form, and the log does not ask the pain questions -- so a mean pain
score is taken over far fewer weeks than a mean for days exercised. Every
figure below is therefore reported with the number of weeks behind it, and
the study report carries a coverage section saying where the gaps are.
"""
import argparse
import re
from pathlib import Path

import pandas as pd

# The reader writes its own words into a field it could not settle on.
# None of them is a measurement, and averaging over them would invent data.
NOT_READ = {"", "nan", "none", "not documented", "uncertain",
            "[illegible]", "[blank]", "[scratched out]"}

PAIN_FIELDS = ("pain_now", "pain_usual", "pain_best", "pain_worst")
ADHERENCE_FIELDS = ("days_exercised", "exercises_per_session")
RUNNING_FIELDS = ("days_ran", "mileage", "running_minutes")

_LEADING_NUMBER = re.compile(r"^~?\s*(\d+(?:\.\d+)?)")


def as_number(value):
    """(number, exact) for a cell, or (None, False) if nothing was read.

    Participants write units and ranges into number fields -- "41 miles",
    "4-5", "~10 miles" -- so a strict float parse would throw away real
    measurements. The leading number is taken instead, and `exact` is False
    so the caller can say how much of a total rests on that reading.
    """
    text = str(value).strip()
    if text.lower() in NOT_READ:
        return None, False
    try:
        return float(text), True
    except ValueError:
        pass
    match = _LEADING_NUMBER.match(text)
    return (float(match.group(1)), False) if match else (None, False)


def as_yesno(value):
    """"Yes"/"No", or None where the reader did not settle on either."""
    text = str(value).strip().lower()
    if text in ("yes", "y"):
        return "Yes"
    if text in ("no", "n"):
        return "No"
    return None


class Column:
    """One numeric column of a participant's weeks, with its denominator.

    `n` is what every mean here is over: a mean with no n beside it cannot
    be read honestly when coverage varies this much between fields.
    """

    def __init__(self, values, approx, missing):
        self.values = values
        self.approx = approx
        self.missing = missing

    @property
    def n(self):
        return len(self.values)

    @property
    def mean(self):
        return sum(self.values) / len(self.values) if self.values else None

    @property
    def total(self):
        return sum(self.values) if self.values else None

    @property
    def first(self):
        return self.values[0] if self.values else None

    @property
    def last(self):
        return self.values[-1] if self.values else None

    @property
    def change(self):
        if len(self.values) < 2:
            return None
        return self.values[-1] - self.values[0]


def column(frame, name):
    """Read one column in week order, keeping only what was actually read."""
    if name not in frame.columns:
        return Column([], 0, len(frame))
    values, approx, missing = [], 0, 0
    for raw in frame[name]:
        number, exact = as_number(raw)
        if number is None:
            missing += 1
        else:
            values.append(number)
            approx += 0 if exact else 1
    return Column(values, approx, missing)


def load(out_dir):
    """Every CSV a run writes that this report reads; missing ones are
    empty frames so a partial output folder still produces a report."""
    def read(name):
        path = out_dir / name
        return pd.read_csv(path) if path.exists() else pd.DataFrame()

    weekly = read("summary.csv")
    if not weekly.empty:
        weekly = weekly.sort_values(["participant_id", "week"]).reset_index(drop=True)
    return {
        "weekly": weekly,
        "visits": read("visits.csv"),
        "unread": read("unread_logs.csv"),
        "log_days": read("exercise_log_days.csv"),
        "review": read("review_queue.csv"),
    }


def visit_fields(visits, pid, visit_type):
    """The one row for a participant's intake / final visit, as a dict."""
    if visits.empty:
        return {}
    rows = visits[(visits["participant_id"] == pid) & (visits["visit_type"] == visit_type)]
    return rows.iloc[0].to_dict() if len(rows) else {}


def participant_metrics(pid, data):
    weekly = data["weekly"]
    mine = weekly[weekly["participant_id"] == pid] if not weekly.empty else pd.DataFrame()
    done = mine[mine["status"] == "completed"] if len(mine) else mine

    intake = visit_fields(data["visits"], pid, "intake")
    final = visit_fields(data["visits"], pid, "final")

    row = {
        "participant_id": pid,
        "weeks_recorded": len(mine),
        "weeks_completed": len(done),
        "weeks_missed": int((mine["status"] == "missed").sum()) if len(mine) else 0,
    }

    # unread_logs.csv lists pages, and most of them are a log's directions
    # or notes page with no table on it. A week only lacks log data when
    # none of its pages gave a row.
    row["weeks_log_unread"] = 0
    if not data["unread"].empty:
        log_days = data["log_days"]
        weeks_read = set(log_days[log_days["participant_id"] == pid]["week"]) if not log_days.empty else set()
        weeks_unread = set(data["unread"][data["unread"]["participant_id"] == pid]["week"])
        row["weeks_log_unread"] = len(weeks_unread - weeks_read)

    if not data["review"].empty:
        row["fields_flagged"] = int((data["review"]["participant_id"] == pid).sum())
    else:
        row["fields_flagged"] = 0

    for name in ADHERENCE_FIELDS + RUNNING_FIELDS:
        col = column(done, name)
        row[f"{name}_mean"] = round(col.mean, 2) if col.mean is not None else None
        row[f"{name}_n"] = col.n
    row["mileage_total"] = column(done, "mileage").total

    # Weekly pain: first and last week that produced a reading, so a
    # participant whose middle weeks came from an Exercise Log still gets a
    # trend across the weeks that did ask the question.
    for name in PAIN_FIELDS:
        col = column(done, name)
        row[f"{name}_first"] = col.first
        row[f"{name}_last"] = col.last
        row[f"{name}_change"] = col.change
        row[f"{name}_n"] = col.n

    # Intake to final is the study's own before/after, and does not depend
    # on how many weekly forms happened to carry the pain questions.
    for name in PAIN_FIELDS:
        start, _ = as_number(intake.get(name, ""))
        end, _ = as_number(final.get(name, ""))
        row[f"{name}_intake"] = start
        row[f"{name}_final"] = end
        row[f"{name}_intake_to_final"] = (end - start) if (start is not None and end is not None) else None

    row["injury_diagnosis"] = intake.get("injury_diagnosis") or ""
    row["age_intake"] = as_number(intake.get("age", ""))[0]
    row["has_intake"] = bool(intake)
    row["has_final"] = bool(final)
    return row


def _num(value, places=1):
    """Counts print as counts: "4", not "4.0"."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return "-"
    if isinstance(value, float):
        return str(int(value)) if value.is_integer() else f"{value:.{places}f}"
    return str(value)


def _signed(value, places=1):
    """A change, signed -- but no sign on zero, where "+0" reads as a gain."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return "-"
    if value == 0:
        return "0"
    body = str(int(abs(value))) if float(abs(value)).is_integer() else f"{abs(value):.{places}f}"
    return ("-" if value < 0 else "+") + body


def render_participant(pid, metrics, data):
    weekly = data["weekly"]
    mine = weekly[weekly["participant_id"] == pid] if not weekly.empty else pd.DataFrame()

    lines = [f"# {pid} - Progress Summary", ""]
    if metrics["injury_diagnosis"]:
        lines += [f"_Intake diagnosis: {metrics['injury_diagnosis']}_", ""]

    if metrics["weeks_recorded"] == 0:
        lines += ["_No weekly sessions on file for this participant; the visit columns below "
                  "are all there is._", ""]
    lines += [
        f"{metrics['weeks_completed']} of {metrics['weeks_recorded']} recorded weeks completed"
        + (f", {metrics['weeks_missed']} missed" if metrics["weeks_missed"] else "")
        + (f", {metrics['weeks_log_unread']} Exercise Log week(s) with no row read"
           if metrics["weeks_log_unread"] else ""),
        "",
        "## Week by week",
        "",
        "| Week | Status | Days exercised | Days ran | Mileage | Pain now | Pain usual | Pain worst |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for _, week in mine.iterrows():
        if week["status"] != "completed":
            lines.append(f"| {week['week']} | {week['status']} | - | - | - | - | - | - |")
            continue
        cells = [_num(as_number(week.get(c, ""))[0])
                 for c in ("days_exercised", "days_ran", "mileage", "pain_now", "pain_usual", "pain_worst")]
        lines.append(f"| {week['week']} | completed | " + " | ".join(cells) + " |")

    lines += ["", "## Across the weeks", "",
              "| Measure | Mean | Weeks it is based on |", "|---|---|---|"]
    for name in ADHERENCE_FIELDS + RUNNING_FIELDS:
        lines.append(f"| {name.replace('_', ' ')} | {_num(metrics[f'{name}_mean'])} "
                     f"| {metrics[f'{name}_n']} of {metrics['weeks_completed']} |")

    lines += ["", "## Pain", "",
              "| Question | First week | Last week | Change | Weeks | Intake | Final | Intake to final |",
              "|---|---|---|---|---|---|---|---|"]
    for name in PAIN_FIELDS:
        lines.append(
            f"| {name.replace('_', ' ')} "
            f"| {_num(metrics[f'{name}_first'])} | {_num(metrics[f'{name}_last'])} "
            f"| {_signed(metrics[f'{name}_change'])} | {metrics[f'{name}_n']} "
            f"| {_num(metrics[f'{name}_intake'])} | {_num(metrics[f'{name}_final'])} "
            f"| {_signed(metrics[f'{name}_intake_to_final'])} |"
        )

    if data["visits"].empty:
        lines += ["", "_visits.csv has not been written yet, so the intake and final columns above "
                      "are blank for every participant. Re-run run_analysis.py to fill them._"]
    elif not metrics["has_intake"] or not metrics["has_final"]:
        missing = [n for n, present in (("intake", metrics["has_intake"]), ("final", metrics["has_final"]))
                   if not present]
        lines += ["", f"_No {' or '.join(missing)} visit on file, so the intake-to-final "
                      f"columns above are blank for this participant._"]

    if metrics["fields_flagged"]:
        lines += ["", f"_{metrics['fields_flagged']} field(s) are in review_queue.csv: the model read them "
                      f"more than once and the readings disagreed. Check those against the source PDF "
                      f"before using any number above clinically._"]

    lines += ["", "---",
              "_Values were transcribed from handwriting by a model and are not a clinical record. "
              "A dash means nothing was read for that field, not that the participant reported zero._"]
    return "\n".join(lines)


def render_study(frame, data):
    n = len(frame)
    lines = ["# Study Progress Report", "",
             f"{n} participants, {int(frame['weeks_completed'].sum())} completed participant-weeks.", ""]

    lines += ["## Outcomes", "", "### Pain, intake to final", "",
              "| Question | Participants with both visits | Mean intake | Mean final | Mean change | Improved | Unchanged | Worse |",
              "|---|---|---|---|---|---|---|---|"]
    for name in PAIN_FIELDS:
        paired = frame[frame[f"{name}_intake_to_final"].notna()]
        if paired.empty:
            lines.append(f"| {name.replace('_', ' ')} | 0 | - | - | - | - | - | - |")
            continue
        change = paired[f"{name}_intake_to_final"]
        lines.append(
            f"| {name.replace('_', ' ')} | {len(paired)} of {n} "
            f"| {paired[f'{name}_intake'].mean():.1f} | {paired[f'{name}_final'].mean():.1f} "
            f"| {change.mean():+.1f} | {int((change < 0).sum())} | {int((change == 0).sum())} "
            f"| {int((change > 0).sum())} |"
        )
    lines += ["", "_Change is final minus intake, so a negative number is less pain._", ""]

    lines += ["### Adherence and running", "",
              "| Measure | Mean across participants | Participants contributing |", "|---|---|---|"]
    for name in ADHERENCE_FIELDS + RUNNING_FIELDS:
        have = frame[frame[f"{name}_mean"].notna()]
        mean = f"{have[f'{name}_mean'].mean():.1f}" if len(have) else "-"
        lines.append(f"| {name.replace('_', ' ')} | {mean} | {len(have)} of {n} |")

    lines += ["", "### Per participant", "",
              "| Participant | Weeks done | Days exercised | Mileage mean | Pain usual intake | Pain usual final | Change |",
              "|---|---|---|---|---|---|---|"]
    for _, row in frame.iterrows():
        lines.append(
            f"| {row['participant_id']} | {row['weeks_completed']} "
            f"| {_num(row['days_exercised_mean'])} | {_num(row['mileage_mean'])} "
            f"| {_num(row['pain_usual_intake'])} | {_num(row['pain_usual_final'])} "
            f"| {_signed(row['pain_usual_intake_to_final'])} |"
        )

    lines += ["", "## Data coverage", "",
              "_What the outcomes above rest on. Read this first: coverage is uneven by field, "
              "because half the participant-weeks come from an Exercise Log that asks about "
              "exercise and running but not about pain._", "",
              "| Field | Weeks with a reading | Of completed weeks |", "|---|---|---|"]
    weeks_done = int(frame["weeks_completed"].sum())
    for name in ADHERENCE_FIELDS + RUNNING_FIELDS + PAIN_FIELDS:
        got = int(frame[f"{name}_n"].sum())
        share = f"{got / weeks_done:.0%}" if weeks_done else "-"
        lines.append(f"| {name.replace('_', ' ')} | {got} | {share} |")

    lines += ["", "| Gap | Count | Who |", "|---|---|---|"]
    # With no visits.csv every participant would be listed as missing both
    # visits, which says the study lost its CRFs rather than that a step
    # has not been run.
    if not data["visits"].empty:
        no_intake = frame[~frame["has_intake"]]["participant_id"].tolist()
        no_final = frame[~frame["has_final"]]["participant_id"].tolist()
        lines += [f"| No intake visit on file | {len(no_intake)} | {', '.join(no_intake) or '-'} |",
                  f"| No final visit on file | {len(no_final)} | {', '.join(no_final) or '-'} |"]
    lines += [f"| Weeks recorded as missed | {int(frame['weeks_missed'].sum())} | - |",
              f"| Exercise Log weeks with no row read | {int(frame['weeks_log_unread'].sum())} | "
              f"{', '.join(frame[frame['weeks_log_unread'] > 0]['participant_id']) or '-'} |",
              f"| Fields awaiting review | {int(frame['fields_flagged'].sum())} | - |"]

    if data["visits"].empty:
        lines += ["", "_visits.csv was not found, so every intake and final column above is blank. "
                      "Re-run run_analysis.py to write it._"]

    lines += ["", "---",
              "_Generated from already-extracted CSVs; no handwriting model was run. "
              "Values came from a model reading handwriting and carry its error rate -- "
              "see the benchmark for per-field accuracy._"]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", required=True,
                        help="A run's output folder, the one holding summary.csv.")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    data = load(out_dir)
    if data["weekly"].empty and data["visits"].empty:
        print(f"No summary.csv or visits.csv in {out_dir}")
        return

    # A participant who attended the CRF visits but never a weekly session
    # has no row in summary.csv at all, and taking the roster from there
    # alone drops them out of the study without saying so.
    pids = set()
    for frame in (data["weekly"], data["visits"]):
        if not frame.empty:
            pids |= set(frame["participant_id"])
    pids = sorted(pids)
    frame = pd.DataFrame([participant_metrics(pid, data) for pid in pids])

    progress_dir = out_dir / "progress"
    progress_dir.mkdir(parents=True, exist_ok=True)
    for _, row in frame.iterrows():
        pid = row["participant_id"]
        (progress_dir / f"{pid}_progress.md").write_text(
            render_participant(pid, row.to_dict(), data), encoding="utf-8")

    metrics_path = out_dir / "progress_metrics.csv"
    frame.to_csv(metrics_path, index=False)
    study_path = out_dir / "study_progress.md"
    study_path.write_text(render_study(frame, data), encoding="utf-8")

    print(f"Participant summaries : {progress_dir}  ({len(frame)} files)")
    print(f"Metrics CSV           : {metrics_path}  ({len(frame)} rows x {len(frame.columns)} cols)")
    print(f"Study report          : {study_path}")
    if data["visits"].empty:
        print("\nvisits.csv not found -- intake/final columns are blank. Re-run run_analysis.py.")


if __name__ == "__main__":
    main()
