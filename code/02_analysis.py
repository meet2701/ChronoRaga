"""Step 2: statistical analysis.

Input : data/clean/intake.csv, data/clean/sessions.csv, data/clean/sessions_all.csv
Output: results/results.json (every number quoted in the report), results/*.csv
Run   : python code/02_analysis.py
"""
import json, warnings
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.formula.api as smf
import pingouin as pg
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA

warnings.filterwarnings("ignore")
rng = np.random.default_rng(2026)
R = {}  # all results

it = pd.read_csv("data/clean/intake.csv", dtype={"pid": str})
s = pd.read_csv("data/clean/sessions.csv", dtype={"pid": str})
sa = pd.read_csv("data/clean/sessions_all.csv", dtype={"pid": str})
valid_all = sa[~sa.flag_test & ~sa.flag_repeat].copy()          # every real first attempt
relaxed = valid_all[valid_all.in_window_relaxed].merge(
    it[["pid", "chronotype", "sleep_mid"]], on="pid", how="left")

OUTCOMES = {"fit": "Natural fit (1 to 10)", "liking": "Liking (1 to 7)",
            "relaxed": "Relaxed vs before (1 to 7)", "would_listen": "Would listen now (1 to 5)",
            "aro_change": "Change in arousal (post minus pre)"}
EMOS = ["emo_peaceful", "emo_happy", "emo_sad", "emo_devotional", "emo_energetic", "emo_tense", "emo_sleepy"]


def holm(pvals):
    p = np.asarray(pvals, float); m = len(p); order = np.argsort(p)
    adj = np.empty(m); run = 0
    for k, i in enumerate(order):
        run = max(run, (m - k) * p[i]); adj[i] = min(1, run)
    return adj

# ------------------------------------------------------------------ sample
R["sample"] = {
    "intake_n": int(len(it)),
    "age_min": int(it.age.min()), "age_max": int(it.age.max()), "age_mean": round(it.age.mean(), 1),
    "male": int((it.gender == "Male").sum()), "female": int((it.gender == "Female").sum()),
    "hind_trained": int(it.hind_trained.sum()),
    "no_hind_pct": round(100 * (1 - it.hind_trained.mean()), 1),
    "chrono_counts": {int(k): int(v) for k, v in it.chronotype.value_counts().sort_index().items()},
    "night_types_pct": round(100 * (it.chronotype >= 4).mean(), 1),
    "morning_types_pct": round(100 * (it.chronotype <= 2).mean(), 1),
    "bed_after_midnight_pct": round(100 * (it.bed_h >= 24).mean(), 1),
    "bed_after_1_pct": round(100 * (it.bed_h >= 25).mean(), 1),
    "bed_after_2_pct": round(100 * (it.bed_h >= 26).mean(), 1),
    "wake_after_8_pct": round(100 * (it.wake_h >= 8).mean(), 1),
    "sleep_mid_mean": round(it.sleep_mid.mean(), 2), "sleep_mid_sd": round(it.sleep_mid.std(), 2),
    "sleep_mid_min": float(it.sleep_mid.min()), "sleep_mid_max": float(it.sleep_mid.max()),
    "sleep_dur_mean": round(it.sleep_dur.mean(), 2),
    "icm_listen_le2_pct": round(100 * (it.icm_listen <= 2).mean(), 1),
    "hearing_mild": int((it.hearing != "No").sum()),
    "rho_chrono_midpoint": [round(x, 3) for x in stats.spearmanr(it.chronotype, it.sleep_mid)],
}
R["sessions"] = {
    "analysed": int(len(s)), "listeners": int(s.pid.nunique()),
    "by_cond": {f"{r}_{sl}": int(n) for (r, sl), n in s.groupby(["raga", "slot"]).size().items()},
    "all_four": int((s.groupby("pid").cond.nunique() == 4).sum()),
    "relaxed_analysed": int(len(relaxed)),
    "relaxed_all_four": int((relaxed.groupby("pid").cond.nunique() == 4).sum()),
    "full_yes": int((s.full_listen == "Yes").sum()), "full_mostly": int((s.full_listen == "Mostly").sum()),
    "full_no": int((s.full_listen == "No").sum()),
    "heard_yes": int((s.heard_before == "Yes").sum()), "heard_notsure": int((s.heard_before == "Not sure").sum()),
}

# order of tracks in the afternoon and at night
order = {}
for sl in ["afternoon", "night"]:
    d = s[s.slot == sl].sort_values("ts").groupby("pid")
    firsts = d.first()
    both = d.track.nunique() == 2
    order[sl] = {"A_first": int((firsts[both].track == "A").sum()),
                 "B_first": int((firsts[both].track == "B").sum())}
    # same day?
R["order"] = order

# ------------------------------------------------------------------ H1: clock alignment
def h1(df, tag):
    out = {}
    pvals = []
    for y in OUTCOMES:
        d = df.dropna(subset=[y])
        m1 = smf.mixedlm(f"{y} ~ C(track, Treatment('A')) * C(slot, Treatment('afternoon'))", d,
                         groups=d["pid"]).fit(reml=False)
        m0 = smf.mixedlm(f"{y} ~ C(track, Treatment('A')) + C(slot, Treatment('afternoon'))", d,
                         groups=d["pid"]).fit(reml=False)
        k1, k0 = len(m1.params), len(m0.params)
        n = len(d)
        bic1 = -2 * m1.llf + k1 * np.log(n); bic0 = -2 * m0.llf + k0 * np.log(n)
        bf01 = float(np.exp((bic1 - bic0) / 2))
        inter = [p for p in m1.params.index if ":" in p][0]
        # treatment coding: cells A-aft=mu, B-aft=mu+t, A-night=mu+s, B-night=mu+t+s+i
        # aligned minus mismatched (average per session) = i/2
        b = m1.params[inter] / 2; se = m1.bse[inter] / 2
        p = float(m1.pvalues[inter]); pvals.append(p)
        tr = [q for q in m0.params.index if "track" in q][0]; sl = [q for q in m0.params.index if "slot" in q][0]
        # paired person-level comparison (people with at least one aligned and one mismatched)
        pp = d.groupby(["pid", "aligned"])[y].mean().unstack()
        pp = pp.dropna()
        diff = pp[True] - pp[False]
        tt = pg.ttest(pp[True], pp[False], paired=True)
        w = stats.wilcoxon(diff) if (diff != 0).any() else None
        out[y] = {"n_sessions": n, "n_people_paired": int(len(pp)),
                  "aligned_mean": round(pp[True].mean(), 2), "mismatched_mean": round(pp[False].mean(), 2),
                  "align_effect": round(float(b), 3), "align_ci": [round(float(b - 1.96 * se), 2), round(float(b + 1.96 * se), 2)],
                  "p_interaction": round(p, 3), "bf01_bic": round(bf01, 2),
                  "bf10_jzs": float(tt["BF10"].iloc[0]), "bf01_jzs": round(1 / float(tt["BF10"].iloc[0]), 2),
                  "dz": round(float(diff.mean() / diff.std(ddof=1)), 2) if diff.std(ddof=1) > 0 else 0.0,
                  "p_wilcoxon": round(float(w.pvalue), 3) if w else 1.0,
                  "track_B_effect": round(float(m0.params[tr]), 3), "track_p": round(float(m0.pvalues[tr]), 3),
                  "night_effect": round(float(m0.params[sl]), 3), "night_p": round(float(m0.pvalues[sl]), 3),
                  }
    adj = holm(pvals)
    for y, a in zip(OUTCOMES, adj):
        out[y]["p_holm"] = round(float(a), 3)
    R[f"h1_{tag}"] = out

h1(s, "strict")
h1(relaxed, "relaxed")

# covariate-adjusted model for fit (sleepiness, chronotype)
d = s.dropna(subset=["fit", "sleepy_pre", "chronotype"])
mc = smf.mixedlm("fit ~ C(track) * C(slot) + sleepy_pre + chronotype", d, groups=d["pid"]).fit(reml=False)
inter = [p for p in mc.params.index if ":" in p][0]
R["h1_cov_fit"] = {"align_effect": round(float(mc.params[inter] / 2), 3), "p": round(float(mc.pvalues[inter]), 3),
                   "sleepy_b": round(float(mc.params["sleepy_pre"]), 3), "sleepy_p": round(float(mc.pvalues["sleepy_pre"]), 3)}

# arousal drop overall
R["arousal"] = {"pre_mean": round(s.aro_pre.mean(), 2), "post_mean": round(s.aro_post.mean(), 2),
                "p_wilcoxon": float(stats.wilcoxon(s.aro_change.dropna()).pvalue),
                "pct_dropped": round(100 * (s.aro_change < 0).mean(), 1),
                "relaxed_ge5_pct": round(100 * (s.relaxed >= 5).mean(), 1)}
R["sleepy_by_slot"] = {sl: round(s[s.slot == sl].sleepy_pre.mean(), 2) for sl in ["afternoon", "night"]}
R["means_by_cond"] = {y: {f"{r}_{sl}": round(v, 2) for (r, sl), v in s.groupby(["raga", "slot"])[y].mean().items()}
                      for y in list(OUTCOMES) + ["sleepy_pre", "val_pre", "stress_pre"]}

# ------------------------------------------------------------------ H2: blind time guess
ANG = lambda idx: 2 * np.pi * (np.asarray(idx) + 0.5) / 8

def circ(idx, mu_idx):
    th = ANG(idx); n = len(th)
    C, S = np.cos(th).sum(), np.sin(th).sum()
    Rn = np.hypot(C, S); rbar = Rn / n
    mean_ang = np.arctan2(S, C) % (2 * np.pi)
    Z = Rn ** 2 / n
    p_ray = float(np.exp(np.sqrt(1 + 4 * n + 4 * (n ** 2 - Rn ** 2)) - (1 + 2 * n)))
    mu = ANG(mu_idx)
    V = Rn * np.cos(mean_ang - mu); u = V * np.sqrt(2 / n)
    p_v = float(1 - stats.norm.cdf(u))
    err = np.minimum((np.asarray(idx) - mu_idx) % 8, (mu_idx - np.asarray(idx)) % 8)
    sim = rng.integers(0, 8, size=(100000, n))
    sim_err = np.minimum((sim - mu_idx) % 8, (mu_idx - sim) % 8).mean(1)
    p_err = float((sim_err <= err.mean()).mean())
    mean_hour = (6 + mean_ang / (2 * np.pi) * 24) % 24
    # axial test: double the angles so that opposite times (dawn and dusk) fall together
    th2 = 2 * th; C2, S2 = np.cos(th2).sum(), np.sin(th2).sum(); Rn2 = np.hypot(C2, S2)
    p_ax = float(np.exp(np.sqrt(1 + 4 * n + 4 * (n ** 2 - Rn2 ** 2)) - (1 + 2 * n)))
    ax_ang = (np.arctan2(S2, C2) % (2 * np.pi)) / 2
    ax_hour = (6 + ax_ang / (2 * np.pi) * 24) % 24
    twilight = int(np.isin(np.asarray(idx), [0, 4]).sum())
    return {"rbar_axial": round(float(Rn2 / n), 3), "p_axial": round(p_ax, 4),
            "axis_hours": [round(float(ax_hour), 2), round(float((ax_hour + 12) % 24), 2)],
            "twilight_n": twilight, "twilight_pct": round(100 * twilight / n, 1),
            "p_twilight_binom": round(float(stats.binomtest(twilight, n, 2 / 8, alternative='greater').pvalue), 5),"n": int(n), "rbar": round(float(rbar), 3), "Z": round(float(Z), 2), "p_rayleigh": round(p_ray, 4),
            "mean_hour": round(float(mean_hour), 2), "V": round(float(V), 2), "u": round(float(u), 2),
            "p_vtest": round(p_v, 3), "mean_err_prahar": round(float(err.mean()), 2),
            "within1_pct": round(100 * float((err <= 1).mean()), 1), "p_err_perm": round(p_err, 3),
            "hits": int((err == 0).sum()), "p_binom": round(float(stats.binomtest(int((err == 0).sum()), n, 1 / 8).pvalue), 3)}

h2 = {}
for raga, mu in [("Multani", 3), ("Bihag", 5)]:
    d = s[s.raga == raga].dropna(subset=["guess_idx"])
    h2[raga] = circ(d.guess_idx.astype(int).values, mu)
    h2[raga]["dist"] = {int(k): int(v) for k, v in d.guess_idx.value_counts().sort_index().items()}
    for sl in ["afternoon", "night"]:
        dd = d[d.slot == sl]
        if len(dd) > 3:
            h2[raga][sl] = circ(dd.guess_idx.astype(int).values, mu)
allg = s.dropna(subset=["guess_idx"])
h2["total_hits"] = int(allg.hit.sum()); h2["total_n"] = int(len(allg))
h2["total_p"] = round(float(stats.binomtest(int(allg.hit.sum()), len(allg), 1 / 8).pvalue), 3)
h2["pooled"] = circ(allg.guess_idx.astype(int).values, 4)
# does the clock time of listening pull the guess? compare guesses by slot (pooled)
for sl in ["afternoon", "night"]:
    g = allg[allg.slot == sl].guess_idx.astype(int)
    h2[f"guess_{sl}_dist"] = {int(k): int(v) for k, v in g.value_counts().sort_index().items()}
ct = pd.crosstab(allg.slot, allg.guess_idx.map(lambda i: "day" if i in (1, 2, 3) else ("morning" if i in (0, 7) else "evening_night")))
chi = stats.chi2_contingency(ct)
h2["slot_vs_guess_table"] = ct.to_dict(); h2["slot_vs_guess_chi2"] = round(float(chi[0]), 2); h2["slot_vs_guess_p"] = round(float(chi[1]), 3)
# permutation test on circular mean difference, night vs afternoon guesses
def cmean(x):
    th = ANG(x); return np.arctan2(np.sin(th).sum(), np.cos(th).sum())
ga = allg[allg.slot == "afternoon"].guess_idx.astype(int).values; gn = allg[allg.slot == "night"].guess_idx.astype(int).values
obs = abs(np.angle(np.exp(1j * (cmean(ga) - cmean(gn)))))
pool = np.concatenate([ga, gn]); cnt = 0
for _ in range(20000):
    rng.shuffle(pool)
    if abs(np.angle(np.exp(1j * (cmean(pool[:len(ga)]) - cmean(pool[len(ga):]))))) >= obs: cnt += 1
h2["slot_meandiff_hours"] = round(float(obs / (2 * np.pi) * 24), 2); h2["slot_meandiff_p"] = round(cnt / 20000, 3)
# paired McNemar: who called each track "morning" (6-9 AM), afternoon pairs
aft = allg[allg.slot == "afternoon"].pivot_table(index="pid", columns="raga", values="guess_idx")
aft = aft.dropna()
mA = aft.Multani == 0; mB = aft.Bihag == 0
b_, c_ = int((mB & ~mA).sum()), int((mA & ~mB).sum())
h2["mcnemar_morning"] = {"only_bihag": b_, "only_multani": c_, "p": round(float(stats.binomtest(b_, b_ + c_, 0.5).pvalue), 3), "n": int(len(aft))}
# confidence and accuracy
h2["conf_hit"] = round(allg[allg.hit].confidence.mean(), 2); h2["conf_miss"] = round(allg[~allg.hit].confidence.mean(), 2)
h2["conf_p"] = round(float(stats.mannwhitneyu(allg[allg.hit].confidence, allg[~allg.hit].confidence).pvalue), 3)
h2["conf_mean"] = {r: round(allg[allg.raga == r].confidence.mean(), 2) for r in ["Multani", "Bihag"]}
R["h2"] = h2

# final reflection (first final-flagged row per person, among all valid rows)
fin = valid_all[valid_all.final_flag == "Yes"].drop_duplicates("pid")
fA = fin.match_A.str.startswith("Afternoon"); fB = fin.match_B.str.startswith("Night")
both = fA & fB
R["final"] = {"n": int(len(fin)), "A_correct": int(fA.sum()), "B_correct": int(fB.sum()), "both": int(both.sum()),
              "p_A": round(float(stats.binomtest(int(fA.sum()), len(fin), 0.5).pvalue), 4),
              "p_B": round(float(stats.binomtest(int(fB.sum()), len(fin), 0.5).pvalue), 4),
              "p_both": round(float(stats.binomtest(int(both.sum()), len(fin), 0.25).pvalue), 4),
              "fav_A": int((fin.favourite == "Track A").sum()), "fav_B": int((fin.favourite == "Track B").sum()),
              "knew_yes": int((fin.knew_theory == "Yes").sum()), "knew_no": int((fin.knew_theory == "No").sum()),
              "knew_notsure": int((fin.knew_theory == "Not sure").sum())}
kn = fin[fin.knew_theory == "Yes"]
R["final"]["knew_yes_both"] = int((kn.match_A.str.startswith("Afternoon") & kn.match_B.str.startswith("Night")).sum())
nk = fin[fin.knew_theory != "Yes"]
R["final"]["notknew_n"] = int(len(nk))
R["final"]["notknew_both"] = int((nk.match_A.str.startswith("Afternoon") & nk.match_B.str.startswith("Night")).sum())
R["final"]["p_notknew_both"] = round(float(stats.binomtest(R["final"]["notknew_both"], len(nk), 0.25).pvalue), 4)
R["final"]["p_both"] = float(stats.binomtest(int(both.sum()), len(fin), 0.25).pvalue)
sg = fin.study_guess.fillna("").str.lower()
R["final"]["guessed_time_purpose"] = int(sg.str.contains("time|day|night|morning|evening|clock").sum())
fin[["pid", "match_A", "match_B", "favourite", "study_guess", "knew_theory", "name_raga", "times_felt_diff"]].to_csv("results/final_reflection.csv", index=False)

# ------------------------------------------------------------------ emotions
emo = {}
pp = s.groupby(["pid", "raga"])[EMOS].mean().unstack()
pv = []
for e in EMOS:
    x = pp[e].dropna()
    w = stats.wilcoxon(x["Multani"], x["Bihag"]) if ((x.Multani - x.Bihag) != 0).any() else None
    emo[e] = {"multani_pct": round(100 * (s[s.raga == "Multani"][e] >= 2).mean(), 1),
              "bihag_pct": round(100 * (s[s.raga == "Bihag"][e] >= 2).mean(), 1),
              "multani_mean": round(s[s.raga == "Multani"][e].mean(), 2), "bihag_mean": round(s[s.raga == "Bihag"][e].mean(), 2),
              "n_pairs": int(len(x)), "p": round(float(w.pvalue), 4) if w else 1.0}
    pv.append(emo[e]["p"])
for e, a in zip(EMOS, holm(pv)):
    emo[e]["p_holm"] = round(float(a), 3)
# slot effect on emotions
for e in EMOS:
    emo[e]["aft_pct"] = round(100 * (s[s.slot == "afternoon"][e] >= 2).mean(), 1)
    emo[e]["night_pct"] = round(100 * (s[s.slot == "night"][e] >= 2).mean(), 1)
R["emotions"] = emo

# ------------------------------------------------------------------ body clock (idea 1)
REF_MID = 2.0     # sleep midpoint of a 10 PM to 6 AM day, the day the prahar scheme assumes
TRAD_CENTRE = {"Multani": 16.5, "Bihag": 22.5}
bc = valid_all.merge(it[["pid", "sleep_mid", "chronotype"]], on="pid", how="left").dropna(subset=["sleep_mid"])
bc = bc[bc.track.notna()].copy()

def hdist(a, b):
    d = np.abs((a - b) % 24); return np.minimum(d, 24 - d)

def body_block(ref):
    df = bc.copy()
    df["shift"] = df.sleep_mid - ref
    df["body_h"] = (df.clock_h - df["shift"]) % 24
    df["d_clock"] = hdist(df.clock_h, df.raga.map(TRAD_CENTRE))
    df["d_body"] = hdist(df.body_h, df.raga.map(TRAD_CENTRE))
    df["body_aligned"] = df.d_body <= 1.5
    df["clock_aligned_c"] = df.d_clock <= 1.5
    return df

bc2 = body_block(REF_MID)
bc2[["pid", "raga", "slot", "clock_h", "sleep_mid", "shift", "body_h", "d_clock", "d_body", "fit", "liking", "relaxed", "would_listen", "guess_idx"]].to_csv("results/body_clock_sessions.csv", index=False)
body = {"ref_mid": REF_MID, "n_sessions": int(len(bc2)), "n_people": int(bc2.pid.nunique()),
        "shift_mean": round(float(bc2.drop_duplicates('pid')["shift"].mean()), 2),
        "shift_min": float(bc2.drop_duplicates('pid')["shift"].min()), "shift_max": float(bc2.drop_duplicates('pid')["shift"].max()),
        "clock_aligned_n": int(bc2.clock_aligned_c.sum()), "body_aligned_n": int(bc2.body_aligned.sum()),
        "both_aligned_n": int((bc2.clock_aligned_c & bc2.body_aligned).sum())}
# how many 'clock aligned' sessions become 'body mismatched', etc.
for y in OUTCOMES:
    d = bc2.dropna(subset=[y])
    res = {}
    for pred in ["d_clock", "d_body"]:
        m = smf.mixedlm(f"{y} ~ {pred} + C(raga)", d, groups=d["pid"]).fit(reml=False)
        m0 = smf.mixedlm(f"{y} ~ C(raga)", d, groups=d["pid"]).fit(reml=False)
        n = len(d)
        bic1 = -2 * m.llf + len(m.params) * np.log(n); bic0 = -2 * m0.llf + len(m0.params) * np.log(n)
        res[pred] = {"b_per_hour": round(float(m.params[pred]), 3),
                     "ci": [round(float(m.conf_int().loc[pred, 0]), 3), round(float(m.conf_int().loc[pred, 1]), 3)],
                     "p": round(float(m.pvalues[pred]), 3), "bf01": round(float(np.exp((bic1 - bic0) / 2)), 2)}
    # binary body aligned vs not
    mb = smf.mixedlm(f"{y} ~ body_aligned + C(raga)", d, groups=d["pid"]).fit(reml=False)
    k = [q for q in mb.params.index if "body_aligned" in q][0]
    res["body_aligned_b"] = round(float(mb.params[k]), 3); res["body_aligned_p"] = round(float(mb.pvalues[k]), 3)
    body[y] = res
# sensitivity to the reference midpoint
sens = {}
for ref in [1.0, 2.0, 3.0, 4.0]:
    df = body_block(ref); d = df.dropna(subset=["fit"])
    m = smf.mixedlm("fit ~ d_body + C(raga)", d, groups=d["pid"]).fit(reml=False)
    sens[str(ref)] = {"b": round(float(m.params["d_body"]), 3), "p": round(float(m.pvalues["d_body"]), 3),
                      "aligned_n": int(df.body_aligned.sum())}
body["sensitivity_fit"] = sens
# does guess follow body time or clock time? circular-circular correlation (Fisher & Lee / Jammalamadaka)
def circcorr(a, b):
    a0 = np.angle(np.exp(1j * a).mean()); b0 = np.angle(np.exp(1j * b).mean())
    sa_, sb_ = np.sin(a - a0), np.sin(b - b0)
    return float((sa_ * sb_).sum() / np.sqrt((sa_ ** 2).sum() * (sb_ ** 2).sum()))
g = bc2.dropna(subset=["guess_idx"])
ga_ = ANG(g.guess_idx.astype(int).values)
cl_ = 2 * np.pi * ((g.clock_h.values - 6) % 24) / 24
bo_ = 2 * np.pi * ((g.body_h.values - 6) % 24) / 24
def perm_corr(a, b, nperm=5000):
    obs = circcorr(a, b); c = 0; bb = b.copy()
    for _ in range(nperm):
        rng.shuffle(bb)
        if abs(circcorr(a, bb)) >= abs(obs): c += 1
    return round(obs, 3), round(c / nperm, 3)
body["guess_vs_clock_r"], body["guess_vs_clock_p"] = perm_corr(ga_, cl_)
body["guess_vs_body_r"], body["guess_vs_body_p"] = perm_corr(ga_, bo_)
R["body"] = body

# chronotype relations
d = s[s.slot == "afternoon"]
R["chrono"] = {
    "sleepy_aft_by_type": {k: round(v, 2) for k, v in d.groupby(pd.cut(d.chronotype, [0, 2, 3, 5], labels=["morning", "neutral", "night"]))["sleepy_pre"].mean().items()},
    "kw_p": round(float(stats.kruskal(*[g.sleepy_pre.dropna() for _, g in d.groupby(pd.cut(d.chronotype, [0, 2, 3, 5]))]).pvalue), 3),
}
dn = s[s.slot == "night"]
R["chrono"]["sleepy_night_by_type"] = {k: round(v, 2) for k, v in dn.groupby(pd.cut(dn.chronotype, [0, 2, 3, 5], labels=["morning", "neutral", "night"]))["sleepy_pre"].mean().items()}
r_ = stats.spearmanr(dn.sleep_mid, dn.sleepy_pre, nan_policy="omit")
R["chrono"]["night_sleepy_vs_mid"] = [round(float(r_[0]), 3), round(float(r_[1]), 3)]
# preference by chronotype among final reflection
# ------------------------------------------------------------------ clustering (idea D)
prof = s.groupby("pid")[EMOS].mean().dropna()
X = prof.values
sil = {}
for k in range(2, 6):
    km = KMeans(n_clusters=k, n_init=50, random_state=0).fit(X)
    sil[k] = round(float(silhouette_score(X, km.labels_)), 3)
best_k = max(sil, key=sil.get)
km = KMeans(n_clusters=best_k, n_init=50, random_state=0).fit(X)
prof["cluster"] = km.labels_
pca = PCA(n_components=2).fit(X)
Z = pca.transform(X); prof["pc1"] = Z[:, 0]; prof["pc2"] = Z[:, 1]
prof = prof.merge(it[["pid", "chronotype", "icm_listen", "instr_enjoy"]].set_index("pid"), left_index=True, right_index=True, how="left")
lk = s.groupby("pid")[["liking", "fit", "relaxed"]].mean()
prof = prof.join(lk)
prof.to_csv("results/clusters.csv")
cl = {"silhouette": sil, "best_k": int(best_k), "pca_var": [round(float(v), 3) for v in pca.explained_variance_ratio_],
      "loadings_pc1": dict(zip(EMOS, [round(float(v), 2) for v in pca.components_[0]])),
      "loadings_pc2": dict(zip(EMOS, [round(float(v), 2) for v in pca.components_[1]]))}
for c_ in range(best_k):
    g = prof[prof.cluster == c_]
    cl[f"c{c_}"] = {"n": int(len(g)), **{e: round(float(g[e].mean()), 2) for e in EMOS},
                    "liking": round(float(g.liking.mean()), 2), "fit": round(float(g.fit.mean()), 2),
                    "relaxed": round(float(g.relaxed.mean()), 2), "chronotype": round(float(g.chronotype.mean()), 2),
                    "icm_listen": round(float(g.icm_listen.mean()), 2), "instr_enjoy": round(float(g.instr_enjoy.mean()), 2)}
# do clusters differ in liking / instrumental enjoyment
groups = [prof[prof.cluster == c_].liking for c_ in range(best_k)]
cl["liking_p"] = round(float(stats.kruskal(*groups).pvalue), 3)
groups = [prof[prof.cluster == c_].instr_enjoy.dropna() for c_ in range(best_k)]
cl["instr_p"] = round(float(stats.kruskal(*groups).pvalue), 3)
groups = [prof[prof.cluster == c_].chronotype.dropna() for c_ in range(best_k)]
cl["chrono_p"] = round(float(stats.kruskal(*groups).pvalue), 3)
R["clusters"] = cl

json.dump(R, open("results/results.json", "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
print(json.dumps(R, indent=1, default=str)[:20000])

# ------------------------------------------------------------------ robustness: quality filtered
q = s[(s.full_listen == "Yes") & (s.heard_before != "Yes")]
h1(q, "quality")
R["sessions"]["quality_n"] = int(len(q))
json.dump(R, open("results/results.json", "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))

# Sprint 4 lead re-checked: later sleepers less sleepy in the afternoon?
a_ = s[s.slot == "afternoon"]
r_ = stats.spearmanr(a_.sleep_mid, a_.sleepy_pre, nan_policy="omit")
R["chrono"]["aft_sleepy_vs_mid"] = [round(float(r_[0]), 3), round(float(r_[1]), 3)]
json.dump(R, open("results/results.json", "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
