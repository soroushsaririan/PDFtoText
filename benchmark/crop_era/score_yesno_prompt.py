"""Score the Yes/No fields alone, to check whether a prompt change helps.

    ./.venv/bin/python benchmark/score_yesno_prompt.py

Yes/No is the only field kind whose answer options are printed on the form,
so an unanswered question still looks like legible text and the [illegible]
escape never fires: the model picks one of the printed words and an
unanswered question enters the study as an answer. This reads every Yes/No
row of the ground-truth sample with the prompt as it stands now and prints
accuracy split by whether the question was actually answered, so a change
to the Yes/No prompt can be judged on the blanks it stops inventing without
counting the answers it starts missing.

Writes benchmark/real_ground_truth_sample_scored_yesno_<tag>.xlsx; pass
--tag to keep a before and an after side by side.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd
from PIL import Image

BENCH_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BENCH_DIR.parent / "src"))
sys.path.insert(0, str(BENCH_DIR))

import consensus  # noqa: E402
import field_reader  # noqa: E402
import prompts  # noqa: E402
from ocr_pipeline import (  # noqa: E402
    TRIMMED_FIELD_KINDS, VLM_MAX_NEW_TOKENS, VLM_MAX_NEW_TOKENS_DEFAULT, _upscale_for_vlm)
from score_ground_truth import SRC_PATH, _load_mlx_generator, normalize  # noqa: E402

BLANKISH = {"<blank>", "[blank]", "blank"}


def read_rows(df, generate):
    answers = []
    for i, row in enumerate(df.itertuples(), start=1):
        crop = Image.open(BENCH_DIR / row.crop).convert("RGB")
        if not field_reader.has_ink(crop):
            answers.append(consensus.BLANK_TEXT)
            continue
        if row.field_kind in TRIMMED_FIELD_KINDS:
            crop = field_reader.trim_to_ink(crop)
        crop = _upscale_for_vlm(crop)
        prompt = prompts.build_prompt(label_context=row.label, field_kind=row.field_kind, style="answer")
        budget = VLM_MAX_NEW_TOKENS.get(row.field_kind, VLM_MAX_NEW_TOKENS_DEFAULT)
        try:
            answers.append(generate(crop, prompt, budget))
        except Exception as exc:
            answers.append(f"[ERROR: {exc}]")
        print(f"  {i}/{len(df)} {row.participant}/{row.field_key} "
              f"gt={row.ground_truth!r} -> {answers[-1]!r}", flush=True)
    return answers


def report(df):
    truth = df["ground_truth"].map(normalize)
    got = df["answer"].map(normalize)
    df = df.assign(_truth=truth, _got=got, match=truth == got)
    answered = ~truth.isin(BLANKISH)
    print(f"\nYes/No fields: {len(df)}  overall {df.match.mean():.0%}")
    print(f"  answered on the form   {int(answered.sum()):3d}   read correctly "
          f"{df.match[answered].mean():.0%}")
    blanks = ~answered
    print(f"  left unanswered        {int(blanks.sum()):3d}   read correctly "
          f"{df.match[blanks].mean():.0%}")
    invented = blanks & ~got.isin(BLANKISH | {"<illegible>", "[illegible]"})
    print(f"  unanswered but given an answer anyway: {int(invented.sum())}")
    lost = answered & got.isin(BLANKISH)
    print(f"  answered but called unanswered:        {int(lost.sum())}")
    return df


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", default="current", help="Suffix for the output sheet.")
    ap.add_argument("--rescore", action="store_true", help="Re-report a saved sheet, no model.")
    args = ap.parse_args()
    out_path = BENCH_DIR / f"real_ground_truth_sample_scored_yesno_{args.tag}.xlsx"

    if args.rescore:
        report(pd.read_excel(out_path))
        return
    df = pd.read_excel(SRC_PATH)
    df = df[df.field_kind == "yesno"].reset_index(drop=True)
    generate, model_name = _load_mlx_generator()
    print(f"Model: {model_name}   {len(df)} Yes/No fields\n")
    df["answer"] = read_rows(df, generate)
    df["prompt_revision"] = prompts.PROMPT_REVISION
    scored = report(df)
    scored.to_excel(out_path, index=False)
    print(f"\n{out_path}")


if __name__ == "__main__":
    main()
