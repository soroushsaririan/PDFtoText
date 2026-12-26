# handwriting_analysis

Analyzes handwritten weekly PT session forms, CRF visit forms, and exit
surveys collected for each study participant (VPT001, VPT002, ...) on the
study USB drive, and produces a per-participant report plus a combined
CSV for stats.

## Requirements

- macOS or Linux (Ubuntu/Debian or Fedora tested)
- Python 3.11
- ~15 GB free disk space (one-time handwriting-model download)
- A free Kaggle account -- only needed for the optional benchmark tools in `benchmark/`

## Setup

Two setup scripts, one per OS -- pick the one matching your machine. Both
do the same thing: install system dependencies, create a Python 3.11
virtual environment, install everything else, generate the synthetic
sample data, and run a first analysis pass against it. The first run also
downloads the handwriting model (~7 GB, one-time, cached under
`~/.cache/huggingface`).

### macOS setup

Requires [Homebrew](https://brew.sh).

```bash
git clone https://github.com/soroushsaririan/PDFtoText.git
cd PDFtoText
./setup.sh
```

### Linux setup

Ubuntu/Debian (via `apt`) or Fedora (via `dnf`) -- installs system packages
with `sudo`. Other distros aren't auto-detected: install Python 3.11
with your package manager, then run the steps in
`setup-linux.sh` by hand.

```bash
git clone https://github.com/soroushsaririan/PDFtoText.git
cd PDFtoText
./setup-linux.sh
```

The Linux script installs `torch`/`torchvision` from the default PyPI
index rather than the CPU-only build, so it picks up an NVIDIA GPU
automatically if drivers are present (falls back to CPU cleanly if not).
It tries `python3.11` first, falls back to the deadsnakes PPA if your
distro's default apt repos don't have it (common on newer Ubuntu releases,
which ship `python3.12` instead), and if that's unreachable too (e.g. a
locked-down network), falls back to whatever Python 3.10+ is already on
the system with a warning -- it doesn't just fail.

> If `git clone` says the destination already exists, either `cd` into
> the existing folder and run `git pull` instead of cloning again, or
> remove the old folder first (`rm -rf PDFtoText`) if it's not needed.

## Running it

Against the bundled sample data:

```bash
./.venv/bin/python src/run_analysis.py
```

Against the real USB drive (macOS mounts under `/Volumes/`, Linux
typically under `/media/$USER/` or `/mnt/`):

```bash
./.venv/bin/python src/run_analysis.py --base-dir /Volumes/USB --out-dir outputs_real       # macOS
./.venv/bin/python src/run_analysis.py --base-dir /media/$USER/USB --out-dir outputs_real   # Linux
```

Output goes to `outputs/reports/` (one markdown report per participant,
with pain/adherence/mileage pulled into a table) and `outputs/summary.csv`
(one row per participant-week, ready for Excel/Python/R). Anything found
that couldn't be matched to a participant/visit/week is listed in each
report under "Files Not Processed" and in `outputs/unmatched_files.csv`,
rather than being silently skipped.

### Fields to verify

## How a page is read

Each page of a form file is rasterised (PDF pages are drawn as images, phone
photos are used as they are) and shown to the vision model whole. There is
no OCR text layer in between: the model is given the list of questions the
form asks and returns every handwritten answer on the page as JSON, in one
call. A first short call says which form the page is (or whether it is an
Exercise Log) and which way up it is, so sideways scans are turned before
they are read. Exercise Log pages are read row by row, Day 1 to Day 7.

Each page is read twice by default, at two different image sizes, and the
two readings are compared field by field. Where they agree the value is
used as-is; where they don't, the best guess is still reported but the
field is also listed in the participant report under "Fields To Verify",
in `outputs/review_queue.csv` (with both readings and the page image), and
in the `needs_review` column of `summary.csv`. `--passes 1` turns this off
(one read per page, faster, every field flagged).

## Command reference

| Flag | What it does |
|---|---|
| `--base-dir PATH` | Folder with `VPT001`, `VPT002`, ... subfolders (default: `sample_usb/`) |
| `--out-dir PATH` | Where reports/CSVs/cache are written (default: `outputs/`) |
| `--keywords-file PATH` | Override the keyword list (default: `config/keywords.txt`) |
| `--engine {mlx,vlm}` | Vision model: `mlx` (Qwen2.5-VL-7B 4-bit, default on Apple Silicon), `vlm` (Qwen2.5-VL-3B via transformers, default elsewhere) |
| `--passes N` | Read each page N times at different sizes and flag fields whose readings disagree (default: 2) |
| `--model NAME` | Use a different model for the chosen engine |
| `--no-vlm` | Skip the model: sort and render files only, read nothing |
| `--participants ID ...` | Only process specific participants, e.g. `VPT001 VPT003` |
| `--force` | Ignore the OCR cache and redo everything |

## Adding keywords

Edit `config/keywords.txt` -- one phrase per line, `#` comments allowed.
Every run automatically searches for them across the handwriting read off
each participant's forms and lists matches with context in that participant's report, plus a
combined `outputs/keyword_hits.csv`.

## Regenerating the sample data

```bash
./.venv/bin/python src/generate_sample_data.py
```

## Measuring how well it reads

`benchmark/real_ground_truth_sample.xlsx` holds 628 fields that a person read
off the forms by hand, 565 of them handwritten answers worth scoring
(participant IDs are printed, so the handwriting reader skips them).

```bash
# show every hand-checked page to the model whole and score each field
# (about 45 minutes; a stopped run picks up where it left off)
./.venv/bin/python benchmark/score_page_reader.py --data-dir "<VPT files folder>"

# turn the scored sheet into the write-up, with a 95% interval per field
./.venv/bin/python benchmark/accuracy_report.py --scored benchmark/real_ground_truth_sample_scored_page.xlsx
```

The scripts that scored the earlier crop-based reader are in
`benchmark/crop_era/`; their scored sheets are the baseline to compare against.

Score a change before adopting it. `accuracy_report.py` writes
`benchmark/accuracy_report.md` from the scored sheet rather than from
anything typed in, so the write-up cannot drift from the measurement, and it
counts the failure kinds apart: a field the model declines to read costs a
minute of checking, while a field it reads wrongly with confidence enters the
study as data.

## Running the tests

The tests cover the model-free logic -- file discovery, page prompts and
reply parsing, field extraction, combining readings, and report rendering --
so they run in under a second with
no model download.

```bash
./.venv/bin/pip install -r requirements-dev.txt   # one-time: installs pytest
./.venv/bin/pytest
```

## Re-installing from scratch

Re-run `./setup.sh` (macOS) or `./setup-linux.sh` (Linux) -- both are safe
to run again.
