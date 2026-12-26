"""Rebuild each benchmark crop with the current cropping code, in place.

    ./.venv/bin/python benchmark/recrop_ground_truth.py

The sheet's ground_truth says what the field on the form actually says, not
what a particular crop happened to show, so a crop can be regenerated under
the same label. Writing to the same paths keeps every row pointing at its
own image: rebuilding the sheet instead would re-derive which labels were
found and could shift rows against labels typed by hand.

Rows whose label cannot be located keep their existing crop and are
reported, so a drop in matched rows is visible rather than silent.
"""
import argparse
import sys
from pathlib import Path

import openpyxl

BENCH_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BENCH_DIR.parent / "src"))

import field_extraction as fx  # noqa: E402
from field_reader import (  # noqa: E402
    answer_crop, label_hits, line_index, next_label_start_x, open_page, page_words,
)

SHEET = BENCH_DIR / "real_ground_truth_sample.xlsx"
LABELS = {key: label for label, key, _ in
          fx.WEEKLY_LABELS + fx.INTAKE_LABELS + fx.FINAL_LABELS + fx.EXIT_LABELS}


def page_for(crop_rel, pdf, page_no):
    """The rendered page a crop came from, under its own batch's pages/."""
    batch = Path(crop_rel).parent
    return BENCH_DIR / batch / "pages" / Path(pdf).stem / f"page_{int(page_no):02d}.png"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    sheet = openpyxl.load_workbook(SHEET).active
    header = [c.value for c in sheet[1]]
    col = {name: i for i, name in enumerate(header)}

    rebuilt = missing_page = no_label = unchanged = 0
    cache = {}
    for row in sheet.iter_rows(min_row=2, values_only=True):
        key, pdf, page_no = row[col["field_key"]], row[col["pdf"]], row[col["page"]]
        crop_rel, kind = row[col["crop"]], row[col["field_kind"]]
        if not crop_rel or key not in LABELS:
            no_label += 1
            continue
        png = page_for(crop_rel, pdf, page_no)
        if not png.exists():
            missing_page += 1
            continue
        if png not in cache:
            image = open_page(png)
            data = page_words(image)
            cache[png] = (image, data, line_index(data))
        image, data, lines = cache[png]

        hits = label_hits(data, lines, LABELS[key])
        occ = int(row[col["occurrence"]] or 1)
        if len(hits) < occ:
            no_label += 1
            continue
        box, line_key = hits[occ - 1]
        crop = answer_crop(image, box, kind,
                           max_x1=next_label_start_x(data, lines.get(line_key, []), box[2]))
        if crop is None:
            no_label += 1
            continue

        out = BENCH_DIR / crop_rel
        before = out.stat().st_size if out.exists() else -1
        if not args.dry_run:
            crop.save(out)
        after = out.stat().st_size if out.exists() else -1
        rebuilt += 1
        unchanged += int(before == after)

    print(f"rebuilt        {rebuilt}")
    print(f"same size      {unchanged}  (crop very likely unchanged)")
    print(f"label not found{no_label:>3}  (kept the existing crop)")
    print(f"page missing   {missing_page:>3}  (kept the existing crop)")


if __name__ == "__main__":
    main()
