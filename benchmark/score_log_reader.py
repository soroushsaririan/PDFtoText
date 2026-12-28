"""Score Exercise Log reading against weekly totals checked by hand.

    ./.venv/bin/python benchmark/score_log_reader.py --pages-dir outputs_real_rerun/rendered_pages

The key (benchmark/log_ground_truth.json, not committed: it holds participant
values) lists rendered log pages and the weekly totals a person read off
each: days exercised, exercises per session, days ran, mileage. A page with
no table has an empty summary. Each page goes through the same classify,
turn and read steps as the full run.
"""
import argparse
import json
import sys
from pathlib import Path

from PIL import Image

BENCH_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BENCH_DIR.parent / "src"))

import ocr_pipeline as op  # noqa: E402

KEYS = ("days_exercised", "exercises_per_session", "days_ran", "mileage")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pages-dir", required=True)
    ap.add_argument("--key", default=str(BENCH_DIR / "log_ground_truth.json"))
    ap.add_argument("--out", default=str(BENCH_DIR / "log_scores.json"))
    args = ap.parse_args()
    pages = json.loads(Path(args.key).read_text())["pages"]
    hits = total = 0
    for entry in pages:
        path = Path(args.pages_dir) / entry["image"]
        page = op.read_page(Image.open(path).convert("RGB"), path, None, 1, op.mlx_generate)
        got, want = page.log_summary or {}, entry["summary"]
        if not want:
            ok = not got
            hits, total = hits + ok, total + 1
            print(f"{entry['image']}: no table -> {page.page_kind} {got or ''} {'ok' if ok else 'WRONG'}")
            continue
        for key in KEYS:
            ok = got.get(key) == want.get(key)
            hits, total = hits + ok, total + 1
            print(f"{entry['image']}: {key} want {want.get(key)} got {got.get(key)} {'' if ok else 'WRONG'}")
        print("   ", page.log_days)
    print(f"\n{hits}/{total} totals right")
    Path(args.out).write_text(json.dumps({"pages": len(pages), "hits": hits, "total": total}))


if __name__ == "__main__":
    main()
