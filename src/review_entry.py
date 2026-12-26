"""Type the fields the reader could not settle on, and keep the answers.

    ./.venv/bin/python src/review_entry.py --out-dir outputs_real_final --serve
    ./.venv/bin/python src/review_entry.py --out-dir outputs_real_final --fields pain --serve
    ./.venv/bin/python src/review_entry.py --out-dir outputs_real_final --apply ~/Downloads/review.csv

--fields sweeps every field of a kind rather than only the flagged ones.
The pain fields need this: two reads agreeing is what lets a value through
unchecked, and on the hand-checked sample the agreed pain values are still
wrong about one time in nine -- not by a little, but by whole points, which
is enough to move a group mean. The queue cannot catch those, because both
reads agreed. Each value is shown with the reported number already filled
in, so confirming is one keystroke and only a correction costs typing.

review_queue.csv lists every field the model read twice without agreeing.
72 of them carry no value at all, and the rest carry a best guess nobody
has checked -- which is most of the pain data, so the study's own
before-and-after rests on them.

Answers are written to review_resolved.csv, NOT into summary.csv, because
run_analysis.py rewrites summary.csv on every run and would erase them.
run_analysis.py reads review_resolved.csv back in, so a hand-typed value
survives any number of re-runs and reaches the reports and the CSVs.

Nothing leaves the machine: the page is served from this folder and points
at page images already on disk.
"""
import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import pandas as pd

RESOLVED_NAME = "review_resolved.csv"
RESOLVED_COLUMNS = ["participant_id", "form", "week", "field", "value"]
KEY_FIELDS = ("participant_id", "form", "week", "field")


def week_key(value):
    """Weeks arrive as 2, "2" or 2.0 depending on who wrote the CSV."""
    if value is None or (isinstance(value, float) and pd.isna(value)) or value == "":
        return ""
    try:
        return str(int(float(value)))
    except (TypeError, ValueError):
        return str(value).strip()


def row_key(row):
    return (str(row["participant_id"]), str(row["form"]), week_key(row.get("week")),
            str(row["field"]))


def load_resolved(out_dir):
    """What has been typed already, keyed the same way the queue is."""
    path = Path(out_dir) / RESOLVED_NAME
    if not path.exists():
        return {}
    frame = pd.read_csv(path)
    return {row_key(r): str(r["value"]) for _, r in frame.iterrows()}


def reported_values(out_dir):
    """What each flagged field currently reports, from the CSVs a run wrote.

    review_queue's own `value` is not always that number. For a field the
    Exercise Log reader totalled, it holds the day the total was questioned
    ("day 6: 31.08 miles") while the week reports the sum (35.28). Keeping
    "the reported value" from the queue would overwrite a correct total
    with a note about one of its parts.
    """
    out_dir = Path(out_dir)
    values = {}
    weekly = out_dir / "summary.csv"
    if weekly.exists():
        for row in pd.read_csv(weekly).itertuples():
            for field in row._fields:
                if field in ("Index", "participant_id", "week", "status"):
                    continue
                value = getattr(row, field)
                if not pd.isna(value):
                    values[(str(row.participant_id), "weekly",
                            week_key(row.week), field)] = str(value)
    visits = out_dir / "visits.csv"
    if visits.exists():
        for row in pd.read_csv(visits).itertuples():
            form = ("exit survey" if row.visit_type == "exit"
                    else f"CRF visit {week_key(row.visit)}")
            for field in row._fields:
                if field in ("Index", "participant_id", "visit_type", "visit",
                             "source", "needs_review"):
                    continue
                value = getattr(row, field)
                if not pd.isna(value):
                    values[(str(row.participant_id), form, "", field)] = str(value)
    return values


def pending(out_dir):
    """Queue entries with no hand-typed answer yet, worst first.

    A field both reads failed on has no value at all, so it is offered
    before the ones that at least carry a guess.
    """
    queue = pd.read_csv(Path(out_dir) / "review_queue.csv")
    reported = reported_values(out_dir)
    done = load_resolved(out_dir)
    rank = {"illegible": 0, "implausible": 1, "review": 2}
    queue["_rank"] = queue["status"].map(lambda s: rank.get(s, 3))
    queue = queue.sort_values(["_rank", "participant_id", "field"])

    items = []
    for _, row in queue.iterrows():
        key = row_key(row)
        if key in done:
            continue
        items.append({
            "key": "|".join(key),
            "participant": row["participant_id"],
            "form": row["form"],
            "week": week_key(row.get("week")),
            "field": row["field"],
            "label": row["label"],
            "status": row["status"],
            "reported": reported.get(key, ""),
            "flagged": "" if pd.isna(row["value"]) else str(row["value"]),
            "readings": "" if pd.isna(row["readings"]) else str(row["readings"]),
            "crop": row["crop"],
        })
    return items


FIELD_GROUPS = {
    "pain": ("pain_now", "pain_usual", "pain_best", "pain_worst"),
    "adherence": ("days_exercised", "exercises_per_session"),
    "running": ("days_ran", "mileage", "running_minutes"),
}

# The same patterns analyze_participant.py files the forms by, so a value
# typed here lands on the key run_analysis.py will look for.
_CRF_RE = re.compile(r"crf\s*visit\s*(\d+)", re.I)
_EXIT_RE = re.compile(r"exit", re.I)
# The run keys a week off the folder the file sits in ("Week 2/"), which a
# rendered-page name no longer carries, so the number has to come out of the
# name itself: "week 2", "Weekly Visit 2", "weekly session 2" all appear.
_WEEK_RES = (re.compile(r"weekly\s*(?:visit|session)\s*(\d+)", re.I),
             re.compile(r"week\s*(\d+)", re.I))
_PID_RE = re.compile(r"VPT\s*(\d+)", re.I)


def form_of(stem):
    """(participant, form, week) for a rendered page folder, or None.

    A guess here is checked against the run's own CSVs before it is used, so
    a name this reads wrongly drops out rather than putting a crop next to
    somebody else's number.
    """
    pid = _PID_RE.match(stem.strip())
    if not pid:
        return None
    participant = f"VPT{int(pid.group(1)):03d}"
    m = _CRF_RE.search(stem)
    if m:
        return participant, f"CRF visit {int(m.group(1))}", ""
    if _EXIT_RE.search(stem):
        return participant, "exit survey", ""
    for pattern in _WEEK_RES:
        m = pattern.search(stem)
        if m:
            return participant, "weekly", str(int(m.group(1)))
    return None


def _crop_src(path, root):
    """How the page should point at a crop.

    The page is served from the repo root, so a crop underneath it is named
    relative to that. An --out-dir somewhere else cannot be served at all;
    the absolute path still works when the file is opened directly, which
    beats refusing to build the sheet.
    """
    path = path.resolve()
    try:
        return str(path.relative_to(root))
    except ValueError:
        return path.as_uri()


def _field_images(out_dir, wanted):
    """{(participant, form, week, field): [image paths]} from the run's
    read cache, which records which page each field was read off."""
    found = defaultdict(list)
    for cache in sorted((Path(out_dir) / "ocr_cache").glob("*.json")):
        try:
            data = json.loads(cache.read_text())
        except (OSError, ValueError):
            continue
        where = form_of(Path(data.get("source", "")).stem)
        if where is None:
            continue
        for page in data.get("pages", []):
            for read in page.get("field_reads", []):
                if read.get("key") in wanted and read.get("crop_path"):
                    path = Path(read["crop_path"])
                    if path not in found[(*where, read["key"])]:
                        found[(*where, read["key"])].append(path)
    return found


def sweep(out_dir, fields):
    """Every read of `fields`, with the page it was read off, in form order.

    Walks the run's read cache rather than the CSVs, because a value can
    only be checked where there is a picture of it to check against.
    Fields already settled by hand are left out -- somebody has looked.
    """
    root = Path(__file__).resolve().parent.parent
    out_dir = Path(out_dir)
    reported = reported_values(out_dir)
    done = load_resolved(out_dir)
    wanted = set(fields)

    crops = _field_images(out_dir, wanted)

    order = {f: i for i, f in enumerate(fields)}
    items, unmatched = [], 0
    for key in sorted(crops, key=lambda k: (k[0], k[1], int(k[2] or 0), order[k[3]])):
        if key in done:
            continue
        # The run did not write a value on this key, so the name was read
        # into the wrong form or week. Showing the crop anyway would invite
        # somebody to correct a row it does not belong to.
        if key not in reported:
            unmatched += 1
            continue
        value = reported[key]
        pid, form, week, field = key
        paths = crops[key]
        items.append({
            "key": "|".join(key),
            "participant": pid, "form": form, "week": week, "field": field,
            "label": field.replace("_", " "),
            "status": "check",
            "reported": value,
            "flagged": "",
            "readings": f"{len(paths)} images on file" if len(paths) > 1 else "",
            "crop": _crop_src(paths[0], root),
            "prefill": True,
        })
    return items, unmatched


def apply_csv(csv_path, out_dir):
    """Merge an exported CSV into review_resolved.csv, keeping earlier work."""
    out_dir = Path(out_dir)
    existing = {}
    path = out_dir / RESOLVED_NAME
    if path.exists():
        for _, r in pd.read_csv(path).iterrows():
            existing[row_key(r)] = r.to_dict()

    written = 0
    with open(csv_path, newline="", encoding="utf-8-sig") as handle:
        for entry in csv.DictReader(handle):
            value = (entry.get("value") or "").strip()
            if not value:
                continue
            pid, form, week, field = entry["key"].split("|")
            existing[(pid, form, week, field)] = {
                "participant_id": pid, "form": form, "week": week,
                "field": field, "value": value,
            }
            written += 1

    # Naming the columns up front keeps an empty merge from writing a
    # headerless file that the next read cannot parse.
    frame = pd.DataFrame(sorted(existing.values(), key=lambda r: (r["participant_id"], r["field"])),
                         columns=RESOLVED_COLUMNS)
    frame.to_csv(path, index=False)
    return written, len(frame), path


PAGE = r"""<!doctype html>
<meta charset="utf-8">
<title>Review queue</title>
<style>
  :root { color-scheme: light dark; --edge: #8883; }
  body { font: 15px/1.5 system-ui, sans-serif; margin: 0; padding: 16px; max-width: 1000px; }
  header { display: flex; gap: 12px; align-items: baseline; flex-wrap: wrap; }
  h1 { font-size: 17px; margin: 0; }
  .meta { color: #888; }
  .question { margin: 12px 0 4px; font-weight: 600; }
  .readings { font: 13px ui-monospace, monospace; color: #888; margin-bottom: 8px; }
  .flag { display: inline-block; padding: 1px 7px; border-radius: 10px; font-size: 12px;
          background: #d9534f22; color: #d9534f; }
  .flag.review { background: #e8a33d22; color: #c8821a; }
  img { max-width: 100%; max-height: 240px; border: 1px solid var(--edge);
        border-radius: 4px; background: #fff; }
  form { display: flex; gap: 8px; flex-wrap: wrap; align-items: center; position: sticky;
         bottom: 0; padding: 12px 0; background: Canvas; border-top: 1px solid var(--edge); }
  input[type=text] { font: inherit; padding: 8px; min-width: 240px; }
  button { font: inherit; padding: 8px 12px; }
  progress { width: 220px; }
  .done { color: #2a7; }
</style>
<header>
  <h1 id="title">Review queue</h1>
  <progress id="bar" value="0"></progress>
  <span class="meta" id="count"></span>
  <button id="export">Download CSV</button>
</header>
<p class="meta" id="where"></p>
<p class="question" id="question"></p>
<p class="readings" id="readings"></p>
<figure id="crop" style="margin:0 0 12px"></figure>
<form id="entry" autocomplete="off">
  <input type="text" id="value" placeholder="what it says" autofocus>
  <button type="submit">Confirm &rarr;</button>
  <button type="button" id="keep">Keep reported</button>
  <button type="button" id="blank">Blank</button>
  <button type="button" id="illegible">Illegible</button>
  <button type="button" id="back">&larr; Back</button>
  <span id="saved"></span>
</form>
<script>
const items = __ITEMS__;
const el = id => document.getElementById(id);
const store = "review-queue-" + (items[0]?.status === "check" ? "sweep-" : "") + items.length;
if (items[0]?.status === "check") {
  el("title").textContent = "Checking " + [...new Set(items.map(i => i.field))].join(", ");
}
const keep = {
  read() { try { return JSON.parse(localStorage.getItem(store) || "{}"); } catch (e) { return {}; } },
  write(v) { try { localStorage.setItem(store, JSON.stringify(v)); } catch (e) { warn(); } },
};
let warned = false;
function warn() {
  if (warned) return;
  warned = true;
  el("saved").textContent = "not saved between visits here -- run with --serve";
}
let answers = keep.read();
let at = items.findIndex(it => !(it.key in answers));
if (at < 0) at = Math.max(items.length - 1, 0);

function show() {
  const it = items[at];
  const flag = it.status === "review" ? "review" : "";
  el("where").innerHTML = `<span class="flag ${flag}">${it.status}</span> ` +
    `${it.participant} · ${it.form}${it.week ? " week " + it.week : ""} · ${it.field}`;
  el("question").textContent = it.label;
  const flagged = it.flagged && it.flagged !== it.reported ? `   ·   flagged: ${it.flagged}` : "";
  el("readings").textContent = `reported: ${it.reported || "(nothing)"}${flagged}   ·   ${it.readings}`;
  el("crop").querySelector("img")?.remove();
  if (it.crop) {
    const img = document.createElement("img");
    img.src = it.crop;
    el("crop").append(img);
  }
  el("value").value = answers[it.key] ?? (it.prefill ? it.reported : "");
  el("value").select();
  const done = Object.keys(answers).length;
  el("bar").max = items.length;
  el("bar").value = done;
  el("count").textContent = `${done} of ${items.length} · showing ${at + 1}`;
  if (!warned) {
    el("saved").textContent = it.key in answers ? "saved" : "";
    el("saved").className = it.key in answers ? "done" : "";
  }
  el("value").focus();
}

function record(value) {
  answers[items[at].key] = value;
  keep.write(answers);
  at = Math.min(at + 1, items.length - 1);
  show();
}

el("entry").addEventListener("submit", e => { e.preventDefault(); record(el("value").value.trim()); });
el("keep").addEventListener("click", () => record(items[at].reported || "[blank]"));
el("blank").addEventListener("click", () => record("[blank]"));
el("illegible").addEventListener("click", () => record("[illegible]"));
el("back").addEventListener("click", () => { at = Math.max(at - 1, 0); show(); });
el("export").addEventListener("click", () => {
  const lines = ["key,value"];
  for (const it of items) {
    if (!(it.key in answers)) continue;
    lines.push(`"${it.key}","${String(answers[it.key]).replace(/"/g, '""')}"`);
  }
  const url = URL.createObjectURL(new Blob([lines.join("\n")], {type: "text/csv"}));
  const a = document.createElement("a");
  a.href = url;
  a.download = "review.csv";
  a.click();
  URL.revokeObjectURL(url);
});
show();
</script>
"""


def serve(port, page_path, root):
    import functools
    import http.server
    import webbrowser

    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(root))
    url = f"http://127.0.0.1:{port}/{page_path.relative_to(root)}"
    with http.server.ThreadingHTTPServer(("127.0.0.1", port), handler) as server:
        print(f"\n{url}\nCtrl-C when done.")
        webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print()


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", required=True, help="A run's output folder.")
    parser.add_argument("--apply", metavar="CSV", help="Merge an exported CSV into review_resolved.csv.")
    parser.add_argument("--serve", nargs="?", type=int, const=8732, default=None)
    parser.add_argument("--fields", metavar="NAMES",
                        help="Check every field of a kind instead of only the flagged ones: "
                             "a group (" + ", ".join(FIELD_GROUPS) + ") or a comma-separated list.")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    if args.apply:
        written, total, path = apply_csv(args.apply, out_dir)
        print(f"Merged {written} value(s); {path} now holds {total}.")
        print("Re-run run_analysis.py to fold them into the reports and CSVs.")
        return

    unmatched = 0
    if args.fields:
        fields = FIELD_GROUPS.get(args.fields.lower()) or \
            tuple(f.strip() for f in args.fields.split(",") if f.strip())
        items, unmatched = sweep(out_dir, fields)
        # One sheet per group, so checking running does not overwrite the
        # adherence sheet somebody is halfway through.
        slug = re.sub(r"[^a-z0-9]+", "-", args.fields.lower()).strip("-")
        page_name = f"review_sheet_{slug}.html"
    else:
        items = pending(out_dir)
        page_name = "review_sheet.html"

    root = Path(__file__).resolve().parent.parent
    page = root / page_name
    page.write_text(PAGE.replace("__ITEMS__", json.dumps(items)), encoding="utf-8")

    if args.fields:
        print(f"{len(items)} field(s) to check across "
              f"{len({i['participant'] for i in items})} participants")
        if unmatched:
            print(f"  {unmatched} crop(s) set aside: their file name does not map onto "
                  f"a row the run wrote, so they cannot be checked safely.")
    else:
        by_status = {}
        for item in items:
            by_status[item["status"]] = by_status.get(item["status"], 0) + 1
        print(f"{len(items)} field(s) still to type")
        for status, count in sorted(by_status.items()):
            print(f"  {status:14s} {count}")

    if args.serve:
        serve(args.serve, page, root)
    else:
        print(f"\nOpen: {page}")


if __name__ == "__main__":
    main()
