# Crop-era benchmark scripts

These scored the old reader: Tesseract found each printed label, the
answer next to it was cropped, and the model read the crop. That reader
was replaced by `src/page_reader.py`, which shows the model the whole
page, so these scripts no longer run against `src/`.

They are kept because their scored sheets (`benchmark/*_scored_*.xlsx`)
are the baseline the page reader is compared to. To re-run one, check out
the last commit that still has `src/field_reader.py`.

The current scorer is `benchmark/score_page_reader.py`.
