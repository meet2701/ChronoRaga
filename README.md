# Chrono Rāga: data, code and report

Final project of the Music Workshop (Music and Health) course, IIIT Hyderabad, 2026.
Poojitha J (2024101088), Meet Parekh (2024101122), Siddharth Sinha (2024112011).

## What is here

- `data/raw/` Intake and Session form responses. Roll numbers are replaced by anonymous codes (R001 to R040).
- `code/` five scripts, run in order:
  1. `01_clean.py` cleaning and merging
  2. `02_analysis.py` mixed models, Bayes factors, circular statistics, body clock model, clustering
  3. `03_themes.py` codebook coding of the open answers (and Cohen's kappa once a second coder fills the sheet)
  4. `04_audio.py` pitch tracking, swara profiles, rāga templates and percussion check (needs the two recordings in `audio/`)
  5. `05_figures.py` every figure in the report
- `results/` all numbers quoted in the report (`results.json`, `themes.json`, `audio.json`) and supporting tables
- `figures/` figures as PDF
- `report/` LaTeX source and the compiled report

## How to reproduce

```
pip install -r requirements.txt
python code/01_clean.py
python code/02_analysis.py
python code/03_themes.py
python code/04_audio.py      # optional, needs audio/TrackA.mp3 and audio/TrackB.mp3
python code/05_figures.py
```

Random seeds are fixed, so the numbers come out the same on every run. The recordings (Pt. Hariprasad Chaurasia, Rāga Multani and Rāga Bihag) are commercial and are not included; the audio results are already saved in `results/` so the figures can be redrawn without them.

## Second coder for the open answers

Open `results/coding_sheet.csv`, fill each `coder2_*` column with 0 or 1 without looking at the `coder1_*` columns, save it as `results/coding_sheet_coder2.csv`, and run `python code/03_themes.py` again. Cohen's kappa for each theme is added to `results/themes.json`.
