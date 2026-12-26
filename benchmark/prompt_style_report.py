"""Two-table report: descriptive prompts (left) vs discriminative prompts (right).

    ./.venv/bin/python benchmark/prompt_style_report.py --out ~/Downloads/Prompt_Style_Report.pdf

Both styles read the same hand-checked crops (34 real fields, participant
ID excluded) with Qwen2.5-VL-7B 4-bit, one read each. Every rate and every
sample in the PDF is pulled from the scored sheets below.

A discriminative reply has a numbered value line, which is compared to the
ground truth directly. A descriptive reply is prose with no value line, so
it passes when the value it names is the ground truth: for a number, the
first number it gives that is not the printed 0-10 scale; for text, the
ground truth appearing in the description; for an empty field, the
description saying nothing is written.
"""
import argparse
import html
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

BENCH_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BENCH_DIR))
sys.path.insert(0, str(BENCH_DIR / "crop_era"))

import prompts  # noqa: E402
from accuracy_report import normalize, wilson  # noqa: E402

DESCRIPTIVE = BENCH_DIR / "real_ground_truth_sample_scored_mlx_descriptive_none.xlsx"
DISCRIMINATIVE = BENCH_DIR / "real_ground_truth_sample_scored_mlx_discriminative_none.xlsx"
ANSWER = BENCH_DIR / "real_ground_truth_sample_scored_mlx_answer_none.xlsx"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

KINDS = [
    ("number", "Number", "Days, visit number, mileage, age"),
    ("pain", "Pain 0-10", "Pain right now"),
    ("text", "Short text", "Tester initials, injury location"),
]

# Says the field holds nothing -- not "no crossed-out entries", which every
# description of a filled field also says.
EMPTY_RE = re.compile(r"\b(blank|empty|nothing (?:is )?written|no handwrit\w*|not filled)\b", re.I)
SCALE_RE = re.compile(r"\b0\s*(?:to|-|–)\s*10\b")
NUMBER_RE = re.compile(r"\b\d+(?:\.\d+)?\b")


def descriptive_value(text, kind):
    text = str(text)
    if text.startswith("[blank]"):
        return "<blank>"
    if kind in ("number", "pain"):
        numbers = NUMBER_RE.findall(SCALE_RE.sub(" ", text))
        if numbers:
            return normalize(numbers[0])
        return "<blank>" if EMPTY_RE.search(text) else "<none named>"
    return text


def descriptive_pass(row):
    truth = normalize(row.ground_truth)
    got = descriptive_value(row.result, row.field_kind)
    if row.field_kind in ("number", "pain") or got == "<blank>":
        return got == truth
    if truth == "<blank>":
        return bool(EMPTY_RE.search(str(row.result)))
    squash = lambda s: re.sub(r"[^a-z0-9]", "", s.lower())
    return squash(truth) in squash(str(row.result))


def discriminative_pass(row):
    return normalize(row.ground_truth) == normalize(row.result)


def load(path, judge):
    df = pd.read_excel(path)
    df = df[df.field_key != "participant_id"].copy()
    df["pass"] = [judge(r) for r in df.itertuples()]
    return df


def rate(rows):
    hits, n = int(rows["pass"].sum()), len(rows)
    lo, hi = wilson(hits, n)
    return f"<b>{hits / n:.0%}</b> ({hits}/{n})<div class=ci>95% CI {lo:.0f}–{hi:.0f}%</div>" if n else "—"


def excerpt(prompt, keep):
    """The lines of a prompt that make it this style, not the shared preamble."""
    lines = [l for l in prompt.splitlines() if l.strip()]
    picked = [l for l in lines if any(k in l for k in keep)]
    picked.append("… + shared rules (ignore printed text, report corrections, [illegible])")
    return "<br>".join(html.escape(l.strip()) for l in picked)


def sample(rows, style):
    """One pass and one fail, real outputs, shortest first."""
    out = []
    for want, tag in ((True, "Pass"), (False, "Fail")):
        pool = rows[rows["pass"] == want].copy()
        if pool.empty:
            continue
        pool["_len"] = pool.result.astype(str).str.len()
        r = pool.sort_values("_len").iloc[0]
        text = str(r.result)
        if style == "discriminative":
            text = next((l for l in str(r.raw_result).splitlines()
                         if re.match(r"\s*\d\.\s*(VALUE|TEXT AS WRITTEN)", l)), text)
        if len(text) > 150:
            text = text[:147].rsplit(" ", 1)[0] + "…"
        out.append(f'<span class="{tag.lower()}">{tag}:</span> truth <b>{html.escape(str(r.ground_truth))}</b> '
                   f'→ “{html.escape(text.strip())}”')
    return "<br><br>".join(out)


def table(df, style):
    body = []
    for kind, name, examples in KINDS:
        rows = df[df.field_kind == kind]
        label = rows.label.iloc[0] if len(rows) else ""
        prompt = prompts.build_prompt(label_context=label, field_kind=kind, style=style)
        if style == "descriptive":
            what = f"Asks the model to describe the ink: {prompts._SUBJECT[kind]}. No final value."
            keep = ["Describe only"] + [l.strip() for l in prompts._FOCUS[kind]]
        else:
            what = f"Asks for fixed numbered fields; the value line is scored. Extracts {prompts._SUBJECT[kind]}."
            keep = [l.split(":")[0] for l in prompts._FIELDS[kind]]
        body.append(
            f"<tr><td><b>{name}</b><div class=ci>{examples}</div></td>"
            f"<td>{html.escape(what)}</td>"
            f"<td class=prompt>{excerpt(prompt, keep)}</td>"
            f"<td>{rate(rows)}</td>"
            f"<td class=samp>{sample(rows, style)}</td></tr>")
    body.append(f"<tr class=total><td><b>All</b></td><td colspan=2>Same 34 fields, one read each</td>"
                f"<td>{rate(df)}</td><td></td></tr>")
    return ("<table><thead><tr><th>Prompt type / ID</th><th>"
            f"{'Descriptive' if style == 'descriptive' else 'Discriminative'} prompt</th>"
            "<th>Sample prompt</th><th>Accuracy report</th><th>Sample of accuracy (output / score)</th>"
            "</tr></thead><tbody>" + "".join(body) + "</tbody></table>")


def page(desc, disc, answer_rate):
    return f"""<!doctype html><html><head><meta charset="utf-8"><title>Prompt Style Report</title>
<style>
@page {{ size: 17in 11in; margin: 0.45in; }}
body {{ font: 9.5pt/1.35 -apple-system, Helvetica, sans-serif; color: #111; margin: 0; }}
h1 {{ font-size: 16pt; margin: 0 0 2px; }}
.sub {{ color: #555; margin-bottom: 12px; }}
.cols {{ display: grid; grid-template-columns: 1fr 1fr; gap: 22px; }}
h2 {{ font-size: 12.5pt; margin: 0 0 6px; }}
table {{ width: 100%; border-collapse: collapse; table-layout: fixed; }}
th {{ text-align: left; font-size: 8.5pt; border-bottom: 1.5px solid #111; padding: 4px; vertical-align: bottom; }}
th:nth-child(1) {{ width: 13%; }} th:nth-child(2) {{ width: 19%; }} th:nth-child(3) {{ width: 27%; }}
th:nth-child(4) {{ width: 13%; }} th:nth-child(5) {{ width: 28%; }}
td {{ padding: 6px 4px; vertical-align: top; border-bottom: 1px solid #ddd; }}
td.prompt {{ font: 7.5pt/1.3 Menlo, monospace; color: #333; }}
td.samp {{ font-size: 8.5pt; }}
.ci {{ color: #777; font-size: 7.5pt; }}
.pass {{ color: #1a7f37; font-weight: 600; }} .fail {{ color: #b42318; font-weight: 600; }}
tr.total td {{ border-top: 1.5px solid #111; border-bottom: none; }}
.foot {{ margin-top: 14px; color: #444; font-size: 8.5pt; }}
</style></head><body>
<h1>Prompt styles for reading handwritten form fields</h1>
<div class="sub">Qwen2.5-VL-7B (4-bit, local) · 34 real hand-checked fields from participant forms · same cropped field image for both styles · one read per field</div>
<div class="cols">
<div><h2>Task 1: Descriptive prompts</h2>{table(desc, "descriptive")}</div>
<div><h2>Task 2: Discriminative prompts</h2>{table(disc, "discriminative")}</div>
</div>
<div class="foot">
For reference on the same 34 fields, the plain “answer only” prompt scored {answer_rate}.
Descriptive replies give no value line, so a pass means the value they name matches the hand-checked answer.
Yes/No fields are not in this sample. Small sample: treat the intervals, not the point estimates, as the result.
</div>
</body></html>"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path.home() / "Downloads" / "Prompt_Style_Report.pdf"))
    args = ap.parse_args()
    desc = load(DESCRIPTIVE, descriptive_pass)
    disc = load(DISCRIMINATIVE, discriminative_pass)
    ans = pd.read_excel(ANSWER)
    ans = ans.merge(disc[["pdf", "page", "field_key"]], on=["pdf", "page", "field_key"])
    hits = int((ans.ground_truth.map(normalize) == ans.result.map(normalize)).sum())
    answer_rate = f"{hits / len(ans):.0%} ({hits}/{len(ans)})"
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "report.html"
        src.write_text(page(desc, disc, answer_rate))
        subprocess.run([CHROME, "--headless", "--disable-gpu", "--no-pdf-header-footer",
                        f"--print-to-pdf={args.out}", str(src)], check=True, capture_output=True)
    print(args.out)


if __name__ == "__main__":
    main()
