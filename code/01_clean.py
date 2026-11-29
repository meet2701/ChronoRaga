"""Step 1: clean and merge the Intake and Session responses.

Input : data/raw/intake_responses.xlsx, data/raw/session_responses.xlsx
Output: data/clean/intake.csv, data/clean/sessions_all.csv, data/clean/sessions.csv,
        results/cleaning_log.txt
Run   : python code/01_clean.py   (from the project folder)
"""
import pandas as pd
import numpy as np

RAW = "data/raw/"
OUT = "data/clean/"
log = []

# ---------------------------------------------------------------- intake
it = pd.read_excel(RAW + "intake_responses.xlsx")
it.columns = ["ts", "consent", "pid", "age", "gender", "year", "hind_train",
              "other_train", "icm_listen", "instr_enjoy", "chronotype",
              "bedtime", "waketime", "hearing", "heart"]
it["pid"] = it["pid"].astype(str).str.replace(r"\.0$", "", regex=True).str.strip()
n0 = len(it)
it = it[it["pid"].str.fullmatch(r"\d{10}|R\d{3}")]    # drops test IDs like P01 (R### = anonymised code)
log.append(f"Intake: {n0} rows, {n0 - len(it)} test row(s) removed, {len(it)} kept")
it = it.drop_duplicates("pid", keep="first")

# bedtime and wake time categories -> hours (bed after midnight counted as 24+)
bed_map = {"10–11 PM": 22.5, "11 PM–12 AM": 23.5, "12–1 AM": 24.5,
           "1–2 AM": 25.5, "After 2 AM": 26.5}
wake_map = {"Before 6 AM": 5.5, "6–7 AM": 6.5, "7–8 AM": 7.5,
            "8–9 AM": 8.5, "After 9 AM": 9.5}
it["bed_h"] = it["bedtime"].map(bed_map)
it["wake_h"] = it["waketime"].map(wake_map)
# sleep midpoint in clock hours after midnight (e.g. 4.5 = 4:30 AM)
it["sleep_mid"] = ((it["bed_h"] + (it["wake_h"] + 24)) / 2) % 24
it["sleep_dur"] = (it["wake_h"] + 24) - it["bed_h"]
it["hind_trained"] = it["hind_train"].notna()
it.to_csv(OUT + "intake.csv", index=False)

# ---------------------------------------------------------------- sessions
s = pd.read_excel(RAW + "session_responses.xlsx")
cols = ["ts", "pid", "cond", "start_time", "val_pre", "aro_pre", "sleepy_pre",
        "stress_pre", "hours_slept", "last2h", "aro_post", "fit", "liking",
        "relaxed", "emo_peaceful", "emo_happy", "emo_sad", "emo_devotional",
        "emo_energetic", "emo_tense", "emo_sleepy", "guess", "confidence",
        "why_time", "describe", "would_listen", "heard_before", "full_listen",
        "comments", "final_flag", "match_A", "match_B", "favourite",
        "study_guess", "knew_theory", "name_raga", "times_felt_diff"]
s.columns = cols
s["pid"] = s["pid"].astype(str).str.replace(r"\.0$", "", regex=True).str.strip()
s["ts"] = pd.to_datetime(s["ts"])
s = s.sort_values("ts").reset_index(drop=True)
log.append(f"Session: {len(s)} raw rows")

cond_map = {"Track A Afternoon": ("A", "afternoon"), "Track B Afternoon": ("B", "afternoon"),
            "Track A Night": ("A", "night"), "Track B Night": ("B", "night")}
s["track"] = s["cond"].map(lambda c: cond_map.get(c, (None, None))[0])
s["slot"] = s["cond"].map(lambda c: cond_map.get(c, (None, None))[1])
s["raga"] = s["track"].map({"A": "Multani", "B": "Bihag"})
s["aligned"] = ((s.track == "A") & (s.slot == "afternoon")) | ((s.track == "B") & (s.slot == "night"))

emo_map = {"Not at all": 0, "Slightly": 1, "Moderately": 2, "Strongly": 3}
for c in [c for c in s.columns if c.startswith("emo_")]:
    s[c] = s[c].map(emo_map)
# time guess -> prahar index, 0 = 6-9 AM ... 7 = 3-6 AM
guess_map = {"Early morning (6–9 AM)": 0, "Late morning (9 AM–12 PM)": 1,
             "Afternoon (12–3 PM)": 2, "Late afternoon (3–6 PM)": 3,
             "Evening / sunset (6–9 PM)": 4, "Night (9 PM–12 AM)": 5,
             "Late night (12–3 AM)": 6, "Pre-dawn (3–6 AM)": 7}
s["guess_idx"] = s["guess"].map(guess_map)
s["trad_idx"] = s["raga"].map({"Multani": 3, "Bihag": 5})
s["hit"] = s["guess_idx"] == s["trad_idx"]
s["aro_change"] = s["aro_post"] - s["aro_pre"]
# listening time = 5 minutes before the form was submitted
s["listen_time"] = s["ts"] - pd.Timedelta(minutes=5)
s["clock_h"] = s["listen_time"].dt.hour + s["listen_time"].dt.minute / 60

# flags
s["flag_test"] = s["track"].isna() | ~s["pid"].str.fullmatch(r"\d{10}|R\d{3}")
s["dup_rank"] = s.groupby(["pid", "cond"]).cumcount()
s["flag_repeat"] = s["dup_rank"] > 0
h = s["clock_h"]
s["in_window"] = np.where(s.slot == "afternoon", (h >= 15) & (h < 18),
                          np.where(s.slot == "night", (h >= 21) | (h < 0.0001), False))
# relaxed window used only as a sensitivity check (night up to 3 AM)
s["in_window_relaxed"] = np.where(s.slot == "afternoon", (h >= 14.5) & (h < 18.5),
                                  np.where(s.slot == "night", (h >= 20.5) | (h < 3), False))
s["flag_fulllisten_no"] = s["full_listen"] == "No"
s["flag_heard"] = s["heard_before"] == "Yes"

s.to_csv(OUT + "sessions_all.csv", index=False)

n = len(s)
step = s[~s.flag_test]; log.append(f"  test rows removed: {n - len(step)}"); n = len(step)
step2 = step[~step.flag_repeat]; log.append(f"  repeat attempts removed (first kept): {n - len(step2)}"); n = len(step2)
step3 = step2[step2.in_window]; log.append(f"  outside time window removed: {n - len(step3)}")
for sl in ["afternoon", "night"]:
    out = step2[(step2.slot == sl) & ~step2.in_window]
    log.append(f"     {sl}: {len(out)} outside ({', '.join(out.listen_time.dt.strftime('%H:%M'))})")
clean = step3.copy()
log.append(f"Analysed sessions: {len(clean)} from {clean.pid.nunique()} listeners")
log.append("  by condition: " + clean.groupby(['raga', 'slot']).size().to_string().replace('\n', '; '))
conds = clean.groupby("pid")["cond"].nunique()
log.append(f"  listeners with all four conditions: {(conds == 4).sum()}")
log.append(f"  listeners with both afternoon tracks: {(clean[clean.slot=='afternoon'].groupby('pid').cond.nunique()==2).sum()}")
log.append(f"  listeners with both night tracks: {(clean[clean.slot=='night'].groupby('pid').cond.nunique()==2).sum()}")
missing_intake = sorted(set(clean.pid) - set(it.pid))
log.append(f"  session listeners missing from intake: {missing_intake}")
clean = clean.merge(it[["pid", "age", "gender", "chronotype", "bed_h", "wake_h", "sleep_mid",
                        "sleep_dur", "hind_trained", "icm_listen", "instr_enjoy", "hearing"]],
                    on="pid", how="left")
clean.to_csv(OUT + "sessions.csv", index=False)

open("results/cleaning_log.txt", "w").write("\n".join(log) + "\n")
print("\n".join(log))
