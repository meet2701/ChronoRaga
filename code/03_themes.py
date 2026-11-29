"""Step 3: code the open answers into themes with a fixed codebook.

Input : data/clean/sessions.csv
Output: results/coding_sheet.csv (coder 1 = codebook, empty columns for a second coder)
        results/themes.json
If a second coder fills the coder2_* columns (0 or 1) and saves the sheet as
results/coding_sheet_coder2.csv, run this script again and it reports Cohen's kappa.
Run   : python code/03_themes.py
"""
import json, os, re, warnings
warnings.filterwarnings("ignore")
import pandas as pd
import numpy as np
from scipy import stats
from sklearn.metrics import cohen_kappa_score

CODEBOOK = {
    "calm_slow": r"\b(calm\w*|slow\w*|peace\w*|sooth\w*|relax\w*|soft\w*|gentle|quiet|silent|serene|unwind|composed|tranquil|pleasant\w*)\b",
    "instrument": r"\b(flute|tanpura|tambura|bansuri|tabla|instrument\w*|drone|strings?)\b",
    "devotional": r"\b(devot\w*|temple\w*|god\w*|pray\w*|aarti|arti|pooja|puja|spiritual|krishna\w*|bhajan\w*|divine|worship|statue|chavithi|meditat\w*)\b",
    "energy_fresh": r"\b(energ\w*|fresh\w*|start\w* (of|the) (the )?day|wak\w*|begin\w*|active|alert|uplift\w*|motivat\w*)\b",
    "sleep_rest": r"\b(sleep\w*|rest|tired|bed|lullaby|drows\w*|end of the day|after (a long|work|the day)|done with|exhaust\w*|wind down)\b",
    "nature_sun": r"\b(sun\w*|dusk|dawn|bird\w*|sky|light|tree\w*|cows?|nature|river|breeze|rain)\b",
    "sad_longing": r"\b(sad\w*|melanchol\w*|longing|plead\w*|lonel\w*|emotional|cry\w*|pain\w*|grief|nostalg\w*)\b",
    "habit_memory": r"\b(usually|used to|heard|remind\w*|memor\w*|childhood|typically|i listen|we listen|generally|associate\w*)\b",
    "no_reason": r"\b(guess\w*|not sure|don'?t know|no idea|random\w*|no reason)\b",
}
LABELS = {"calm_slow": "Slow, calm or peaceful sound", "instrument": "Named an instrument",
          "devotional": "Devotional, temple or prayer", "energy_fresh": "Energy, freshness or a start",
          "sleep_rest": "Sleep, rest or end of day", "nature_sun": "Sun, sky or nature imagery",
          "sad_longing": "Sadness or longing", "habit_memory": "Habit or memory",
          "no_reason": "No clear reason"}

s = pd.read_csv("data/clean/sessions.csv", dtype={"pid": str})
s["why_text"] = s["why_time"].fillna("").astype(str)
s["imag_text"] = s["describe"].fillna("").astype(str)
for k, pat in CODEBOOK.items():
    s[f"why_{k}"] = s.why_text.str.lower().str.contains(pat, regex=True).astype(int)
    s[f"img_{k}"] = s.imag_text.str.lower().str.contains(pat, regex=True).astype(int)

sheet = s[["pid", "raga", "slot", "guess", "why_text", "imag_text"] + [f"why_{k}" for k in CODEBOOK]].copy()
sheet = sheet.rename(columns={f"why_{k}": f"coder1_{k}" for k in CODEBOOK})
for k in CODEBOOK:
    sheet[f"coder2_{k}"] = ""
sheet.to_csv("results/coding_sheet.csv", index=False)

T = {"n_answers": int(len(s)), "labels": LABELS, "why": {}, "imagine": {}}
s["guess_group"] = s.guess_idx.map(lambda i: "morning" if i in (0, 7) else ("day" if i in (1, 2, 3) else "evening_night"))
for k in CODEBOOK:
    T["why"][k] = {"all": int(s[f"why_{k}"].sum()),
                   "Multani": int(s[s.raga == "Multani"][f"why_{k}"].sum()),
                   "Bihag": int(s[s.raga == "Bihag"][f"why_{k}"].sum()),
                   "morning": int(s[s.guess_group == "morning"][f"why_{k}"].sum()),
                   "day": int(s[s.guess_group == "day"][f"why_{k}"].sum()),
                   "evening_night": int(s[s.guess_group == "evening_night"][f"why_{k}"].sum())}
    T["imagine"][k] = {"all": int(s[f"img_{k}"].sum()),
                       "Multani": int(s[s.raga == "Multani"][f"img_{k}"].sum()),
                       "Bihag": int(s[s.raga == "Bihag"][f"img_{k}"].sum())}
T["group_n"] = s.guess_group.value_counts().to_dict()
T["any_theme_pct"] = round(100 * (s[[f"why_{k}" for k in CODEBOOK if k != "no_reason"]].sum(1) > 0).mean(), 1)
# the same cue used for opposite times: calm/slow among morning vs evening-night guesses
tab = pd.crosstab(s.guess_group.isin(["morning"]), s.why_calm_slow)
T["calm_morning_vs_evening"] = {"morning_pct": round(100 * s[s.guess_group == "morning"].why_calm_slow.mean(), 1),
                                "evening_night_pct": round(100 * s[s.guess_group == "evening_night"].why_calm_slow.mean(), 1)}
T["devotional_split"] = {"morning_pct": round(100 * s[s.guess_group == "morning"].why_devotional.mean(), 1),
                         "evening_night_pct": round(100 * s[s.guess_group == "evening_night"].why_devotional.mean(), 1)}
T["energy_split"] = {"morning_pct": round(100 * s[s.guess_group == "morning"].why_energy_fresh.mean(), 1),
                     "evening_night_pct": round(100 * s[s.guess_group == "evening_night"].why_energy_fresh.mean(), 1)}
T["sleep_split"] = {"morning_pct": round(100 * s[s.guess_group == "morning"].why_sleep_rest.mean(), 1),
                    "evening_night_pct": round(100 * s[s.guess_group == "evening_night"].why_sleep_rest.mean(), 1)}
fe = stats.fisher_exact(pd.crosstab(s[s.guess_group != "day"].guess_group, s[s.guess_group != "day"].why_energy_fresh))
T["energy_fisher_p"] = round(float(fe[1]), 4)
fs = stats.fisher_exact(pd.crosstab(s[s.guess_group != "day"].guess_group, s[s.guess_group != "day"].why_sleep_rest))
T["sleep_fisher_p"] = round(float(fs[1]), 4)

# Cohen's kappa if a second coder has filled the sheet
if os.path.exists("results/coding_sheet_coder2.csv"):
    c2 = pd.read_csv("results/coding_sheet_coder2.csv")
    T["kappa"] = {k: round(float(cohen_kappa_score(c2[f"coder1_{k}"], c2[f"coder2_{k}"].astype(int))), 3) for k in CODEBOOK}

json.dump(T, open("results/themes.json", "w"), indent=1)
print(json.dumps(T, indent=1))
