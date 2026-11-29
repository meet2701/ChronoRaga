"""Step 5: all figures used in the report (saved as PDF in figures/).
Run: python code/05_figures.py  (after steps 1 to 4)
"""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Wedge, FancyArrowPatch

plt.rcParams.update({"font.family": "serif", "font.serif": ["DejaVu Serif"], "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 9.5,
                     "axes.labelsize": 9, "legend.frameon": False, "figure.dpi": 150,
                     "savefig.bbox": "tight", "pdf.fonttype": 42})
MUL, BIH, GREY, LIGHT = "#a0522d", "#2f4b7c", "#7f7f7f", "#d9d9d9"
R = json.load(open("results/results.json")); T = json.load(open("results/themes.json")); A = json.load(open("results/audio.json"))
s = pd.read_csv("data/clean/sessions.csv", dtype={"pid": str})
it = pd.read_csv("data/clean/intake.csv", dtype={"pid": str})
PRAHAR = ["6 to 9\nAM", "9 AM to\n12 PM", "12 to 3\nPM", "3 to 6\nPM", "6 to 9\nPM", "9 PM to\n12 AM", "12 to 3\nAM", "3 to 6\nAM"]
SW = ["S", "r", "R", "g", "G", "M", "M'", "P", "d", "D", "n", "N"]

def save(name):
    plt.savefig(f"figures/{name}.pdf"); plt.close()

# 1. Samay Chakra wheel with our two ragas
fig, ax = plt.subplots(figsize=(4.6, 4.6)); ax.set_aspect("equal"); ax.axis("off")
sky = ["#f3e2b3", "#f7efcf", "#fbf6e3", "#f3ddb0", "#d9b8a0", "#9aa7c2", "#7d8aa8", "#b9b4c8"]
labels = ["Prahar 1 (day)\n6 to 9 AM", "Prahar 2\n9 AM to 12 PM", "Prahar 3\n12 to 3 PM", "Prahar 4\n3 to 6 PM",
          "Prahar 1 (night)\n6 to 9 PM", "Prahar 2\n9 PM to 12 AM", "Prahar 3\n12 to 3 AM", "Prahar 4\n3 to 6 AM"]
for i in range(8):
    th1 = 90 - i * 45; th0 = th1 - 45      # clockwise from the top, 6 AM at the top
    ax.add_patch(Wedge((0, 0), 1, th0, th1, width=0.45, facecolor=sky[i], edgecolor="white", lw=1.5))
    mid = np.deg2rad((th0 + th1) / 2)
    ax.text(0.775 * np.cos(mid), 0.775 * np.sin(mid), labels[i], ha="center", va="center", fontsize=6.3)
for name, i, col in [("Multani", 3, MUL), ("Bihag", 5, BIH)]:
    mid = np.deg2rad(90 - i * 45 - 22.5)
    ax.annotate(f"Rāga {name}", xy=(1.0 * np.cos(mid), 1.0 * np.sin(mid)), xytext=(1.33 * np.cos(mid), 1.33 * np.sin(mid)),
                ha="center", va="center", fontsize=8, color=col, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=col, lw=1))
ax.text(0, 0.07, "Samay", ha="center", fontsize=10); ax.text(0, -0.1, "Chakra", ha="center", fontsize=10)
ax.set_xlim(-1.55, 1.55); ax.set_ylim(-1.55, 1.55)
save("fig_wheel")

# 2. sample: chronotype and bedtime
fig, axs = plt.subplots(1, 2, figsize=(6.4, 2.3))
cc = it.chronotype.value_counts().sort_index()
axs[0].bar(cc.index, cc.values, color=[MUL, MUL, GREY, BIH, BIH], width=0.65)
axs[0].set_xticks([1, 2, 3, 4, 5], ["1\nmorning", "2", "3\nneutral", "4", "5\nnight"]); axs[0].set_ylabel("Listeners")
axs[0].set_title("Chronotype (self rated)")
order = ["10–11 PM", "11 PM–12 AM", "12–1 AM", "1–2 AM", "After 2 AM"]
bc = it.bedtime.value_counts().reindex(order).fillna(0)
axs[1].bar(range(5), bc.values, color=GREY, width=0.65)
axs[1].set_xticks(range(5), ["10 to\n11 PM", "11 PM to\n12 AM", "12 to\n1 AM", "1 to\n2 AM", "after\n2 AM"], fontsize=6.5); axs[1].set_title("Usual bedtime on weekdays")
save("fig_sample")

# 3. sleep midpoint vs the traditional day
fig, ax = plt.subplots(figsize=(5.2, 2.2))
vals = it.sleep_mid.round(2)
bins = np.arange(1.75, 6.5, 0.5)
ax.hist(vals, bins=bins, color=BIH, alpha=0.85, rwidth=0.85)
ax.axvline(2.0, color=MUL, lw=1.5, ls="--"); ax.text(2.05, ax.get_ylim()[1] * 0.85, "10 PM to 6 AM day\n(midpoint 2 AM)", color=MUL, fontsize=7)
ax.axvline(R["sample"]["sleep_mid_mean"], color="black", lw=1)
ax.text(R["sample"]["sleep_mid_mean"] + 0.05, ax.get_ylim()[1] * 0.6, f"our mean {int(R['sample']['sleep_mid_mean'])}:{int(round((R['sample']['sleep_mid_mean']%1)*60)):02d} AM", fontsize=7)
ax.set_xticks(range(2, 7), [f"{h} AM" for h in range(2, 7)]); ax.set_xlabel("Sleep midpoint"); ax.set_ylabel("Listeners")
save("fig_midpoint")

# 4. interaction plots
fig, axs = plt.subplots(1, 4, figsize=(7.0, 2.3))
for ax, (y, lab) in zip(axs, [("fit", "Natural fit (1 to 10)"), ("liking", "Liking (1 to 7)"), ("relaxed", "Relaxed vs before (1 to 7)"), ("would_listen", "Would listen now (1 to 5)")]):
    for raga, col, off in [("Multani", MUL, -0.04), ("Bihag", BIH, 0.04)]:
        m, e = [], []
        for sl in ["afternoon", "night"]:
            v = s[(s.raga == raga) & (s.slot == sl)][y].dropna()
            m.append(v.mean()); e.append(1.96 * v.std(ddof=1) / np.sqrt(len(v)))
        ax.errorbar(np.array([0, 1]) + off, m, yerr=e, color=col, marker="o", ms=4, capsize=2, lw=1.2, label=raga)
    ax.set_xticks([0, 1], ["Afternoon", "Night"]); ax.set_title(lab, fontsize=8); ax.set_xlim(-0.4, 1.4)
axs[0].legend(fontsize=7, loc="lower left")
plt.tight_layout(); save("fig_interaction")

# 5. forest plot of the alignment effect
fig, ax = plt.subplots(figsize=(5.6, 2.6))
names = {"fit": "Natural fit", "liking": "Liking", "relaxed": "Relaxed", "would_listen": "Would listen", "aro_change": "Arousal change"}
for k, (key, lab) in enumerate(names.items()):
    for tag, col, dy in [("strict", "black", 0.12), ("relaxed", GREY, -0.12)]:
        r = R[f"h1_{tag}"][key]
        ax.plot(r["align_ci"], [-k + dy] * 2, color=col, lw=1.3)
        ax.plot(r["align_effect"], -k + dy, "o", color=col, ms=4)
    ax.text(1.55, -k, f"BF$_{{01}}$ = {R['h1_strict'][key]['bf01_jzs']:.1f}", va="center", fontsize=7)
ax.axvline(0, color=LIGHT, lw=1); ax.set_yticks([-k for k in range(5)], list(names.values()))
ax.set_xlabel("Aligned minus mismatched (rating points, 95% interval)"); ax.set_xlim(-1.3, 2.1)
ax.plot([], [], "o-", color="black", label="planned window"); ax.plot([], [], "o-", color=GREY, label="night until 3 AM")
ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.45, 1.16), ncol=2)
save("fig_forest")

# 6. guess distribution
fig, ax = plt.subplots(figsize=(6.6, 2.6))
x = np.arange(8)
for raga, col, off in [("Multani", MUL, -0.2), ("Bihag", BIH, 0.2)]:
    d = R["h2"][raga]["dist"]; n = R["h2"][raga]["n"]
    v = [100 * d.get(str(i), 0) / n for i in range(8)]
    ax.bar(x + off, v, width=0.38, color=col, label=f"{raga} (n = {n})")
ax.axhline(12.5, color=GREY, ls=":", lw=1); ax.text(7.45, 13.2, "chance", fontsize=7, color=GREY, ha="right")
for i, col in [(3, MUL), (5, BIH)]:
    ax.annotate("", xy=(i, 0.5), xytext=(i, -7), arrowprops=dict(arrowstyle="->", color=col, lw=1.4), annotation_clip=False)
ax.set_xticks(x, PRAHAR, fontsize=7); ax.set_ylabel("Share of guesses (%)"); ax.legend(fontsize=7)
save("fig_guess")

# 7. rose plots
fig, axs = plt.subplots(1, 2, figsize=(6.2, 3.1), subplot_kw={"projection": "polar"})
for ax, raga, col, trad in [(axs[0], "Multani", MUL, 3), (axs[1], "Bihag", BIH, 5)]:
    d = R["h2"][raga]["dist"]; n = R["h2"][raga]["n"]
    th = 2 * np.pi * (np.arange(8) + 0.5) / 8
    v = np.array([d.get(str(i), 0) / n for i in range(8)])
    ax.set_theta_zero_location("N"); ax.set_theta_direction(-1)
    ax.bar(th, v, width=2 * np.pi / 8 * 0.9, color=col, alpha=0.75)
    ax.bar(th[trad], v.max() * 1.08, width=2 * np.pi / 8 * 0.9, fill=False, edgecolor="black", lw=1.2, ls="--")
    h = R["h2"][raga]; ang = 2 * np.pi * ((h["mean_hour"] - 6) % 24) / 24
    ax.annotate("", xy=(ang, h["rbar"] * v.max() * 2.2), xytext=(0, 0), arrowprops=dict(arrowstyle="->", color="black", lw=1.5))
    ax.set_xticks(2 * np.pi * np.arange(0, 8, 2) / 8, ["6 AM", "12 PM", "6 PM", "12 AM"], fontsize=7)
    ax.set_yticklabels([]); ax.grid(color=LIGHT, lw=0.6)
    ax.set_title(f"{raga}: mean direction {int(h['mean_hour']) % 12 or 12}:{int(round((h['mean_hour'] % 1) * 60)):02d} {'PM' if h['mean_hour'] >= 12 else 'AM'}", fontsize=8.5, pad=14)
save("fig_rose")

# 8. emotions
fig, ax = plt.subplots(figsize=(5.8, 2.6))
emos = [("emo_peaceful", "Peaceful"), ("emo_devotional", "Devotional"), ("emo_happy", "Happy"), ("emo_sleepy", "Sleepy"),
        ("emo_energetic", "Energetic"), ("emo_sad", "Sad or longing"), ("emo_tense", "Tense or restless")]
y = np.arange(len(emos))[::-1]
ax.barh(y + 0.18, [R["emotions"][e]["multani_pct"] for e, _ in emos], height=0.34, color=MUL, label="Multani")
ax.barh(y - 0.18, [R["emotions"][e]["bihag_pct"] for e, _ in emos], height=0.34, color=BIH, label="Bihag")
for yy, (e, _) in zip(y, emos):
    if R["emotions"][e]["p_holm"] < 0.05:
        ax.text(max(R["emotions"][e]["multani_pct"], R["emotions"][e]["bihag_pct"]) + 2, yy, "*", va="center", fontsize=11)
ax.set_yticks(y, [l for _, l in emos]); ax.set_xlabel("Felt it moderately or strongly (% of sessions)"); ax.legend(fontsize=7, loc="lower right")
save("fig_emotions")

# 9. themes split by guessed time
fig, ax = plt.subplots(figsize=(6.0, 2.8))
keys = ["calm_slow", "devotional", "energy_fresh", "sleep_rest", "instrument", "nature_sun", "sad_longing", "habit_memory"]
nm, ne = T["group_n"]["morning"], T["group_n"]["evening_night"]
y = np.arange(len(keys))[::-1]
ax.barh(y + 0.18, [100 * T["why"][k]["morning"] / nm for k in keys], height=0.34, color="#c9a227", label=f"guessed morning (n = {nm})")
ax.barh(y - 0.18, [100 * T["why"][k]["evening_night"] / ne for k in keys], height=0.34, color="#4a4a6a", label=f"guessed evening or night (n = {ne})")
ax.set_yticks(y, [T["labels"][k] for k in keys]); ax.set_xlabel("Answers mentioning the theme (%)"); ax.legend(fontsize=7, loc="lower right")
save("fig_themes")

# 10. body clock: clock time vs body time of every session
bcs = pd.read_csv("results/body_clock_sessions.csv")
fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.7))
def wrap(h): return np.where(h < 12, h + 24, h)
for raga, col in [("Multani", MUL), ("Bihag", BIH)]:
    d = bcs[bcs.raga == raga]
    axs[0].scatter(wrap(d.clock_h), wrap(d.body_h), s=10, color=col, alpha=0.7, label=raga)
lim = [12, 30]
axs[0].plot(lim, lim, color=LIGHT, lw=1)
axs[0].axhspan(15, 18, color=MUL, alpha=0.08); axs[0].axhspan(21, 24, color=BIH, alpha=0.08)
axs[0].set_xticks([12, 15, 18, 21, 24, 27], ["12 PM", "3 PM", "6 PM", "9 PM", "12 AM", "3 AM"], fontsize=7)
axs[0].set_yticks([12, 15, 18, 21, 24, 27], ["12 PM", "3 PM", "6 PM", "9 PM", "12 AM", "3 AM"], fontsize=7)
axs[0].set_xlabel("Clock time of listening"); axs[0].set_ylabel("Body time of listening"); axs[0].legend(fontsize=7, loc="upper left")
axs[0].set_title("Each dot is one session", fontsize=8)
names2 = {"fit": "Natural fit", "liking": "Liking", "relaxed": "Relaxed", "would_listen": "Would listen"}
for k, (key, lab) in enumerate(names2.items()):
    for pred, col, dy in [("d_clock", "black", 0.12), ("d_body", BIH, -0.12)]:
        r = R["body"][key][pred]
        axs[1].plot(r["ci"], [-k + dy] * 2, color=col, lw=1.3); axs[1].plot(r["b_per_hour"], -k + dy, "o", color=col, ms=4)
axs[1].axvline(0, color=LIGHT); axs[1].set_yticks([-k for k in range(4)], list(names2.values()))
axs[1].set_xlabel("Change per hour away from the rāga's time")
axs[1].plot([], [], "o-", color="black", label="clock time"); axs[1].plot([], [], "o-", color=BIH, label="body time")
axs[1].legend(fontsize=7, loc="lower left")
plt.tight_layout(); save("fig_body")

# 11. personal Samay Chakra example wheels
fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.9))
for ax, (mid, title) in zip(axs, [(2.0, "Midpoint 2 AM\n(10 PM to 6 AM)"), (4.5, "Midpoint 4:30 AM\n(our average)"), (6.0, "Midpoint 6 AM\n(2 AM to 10 AM)")]):
    ax.set_aspect("equal"); ax.axis("off"); shift = mid - 2.0
    for i in range(8):
        start_clock = (6 + i * 3 + shift)
        th1 = 90 - (start_clock - 6) / 24 * 360; th0 = th1 - 45
        ax.add_patch(Wedge((0, 0), 1, th0, th1, width=0.5, facecolor=sky[i], edgecolor="white", lw=1))
    for hh, lab in [(6, "6 AM"), (12, "12 PM"), (18, "6 PM"), (0, "12 AM")]:
        a = np.deg2rad(90 - (hh - 6) / 24 * 360); ax.text(1.22 * np.cos(a), 1.22 * np.sin(a), lab, ha="center", va="center", fontsize=7)
    # mark 10:30 PM session
    a = np.deg2rad(90 - (22.5 - 6) / 24 * 360)
    ax.annotate("", xy=(1.0 * np.cos(a), 1.0 * np.sin(a)), xytext=(0, 0), arrowprops=dict(arrowstyle="->", color="black", lw=1.2))
    ax.set_title(title, fontsize=7.5); ax.set_xlim(-1.4, 1.4); ax.set_ylim(-1.4, 1.4)
save("fig_personal_wheels")

# 12. clusters
cl = pd.read_csv("results/clusters.csv", dtype={"pid": str})
fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.6))
cols = [GREY, BIH]
for c in sorted(cl.cluster.unique()):
    d = cl[cl.cluster == c]
    axs[0].scatter(d.pc1, d.pc2, s=16, color=cols[c], label=f"Type {c + 1} (n = {len(d)})")
axs[0].set_xlabel("Component 1 (warmth)"); axs[0].set_ylabel("Component 2 (sleepiness)"); axs[0].legend(fontsize=7)
E = ["emo_peaceful", "emo_happy", "emo_sad", "emo_devotional", "emo_energetic", "emo_tense", "emo_sleepy"]
lab = ["Peace", "Happy", "Sad", "Devot.", "Energy", "Tense", "Sleepy"]
x = np.arange(7)
for c in sorted(cl.cluster.unique()):
    axs[1].bar(x + (c - 0.5) * 0.38, cl[cl.cluster == c][E].mean().values, width=0.38, color=cols[c])
axs[1].set_xticks(x, lab, fontsize=7); axs[1].set_ylabel("Mean rating (0 to 3)")
plt.tight_layout(); save("fig_clusters")

# 13. swara histograms from the audio
fig, axs = plt.subplots(2, 1, figsize=(6.4, 3.6), sharex=True)
cents = np.arange(5, 1200, 10)
for ax, tag, col, raga in [(axs[0], "A", MUL, "Track A, Multani"), (axs[1], "B", BIH, "Track B, Bihag")]:
    h = np.array(A[tag]["fine_hist"]) * 100
    ax.fill_between(cents, h, color=col, alpha=0.8, step="mid")
    ax.set_ylabel("% of time"); ax.set_title(raga, fontsize=8.5, loc="left")
    for i, sw in enumerate(SW):
        ax.axvline(i * 100, color=LIGHT, lw=0.6, zorder=0)
axs[1].set_xticks(np.arange(0, 1200, 100), SW); axs[1].set_xlabel("Swara (distance above Sa, 10 cent bins)")
save("fig_swara_hist")

# 14. pitch contour and tabla energy
fig, axs = plt.subplots(3, 1, figsize=(6.6, 5.4), sharex=True, gridspec_kw={"height_ratios": [1.3, 1.3, 0.7]})
tonic = A["tonic_hz"]
for ax, tag, col, raga in [(axs[0], "A", MUL, "Track A, Multani"), (axs[1], "B", BIH, "Track B, Bihag")]:
    z = np.load(f"results/pitch_{tag}.npz", allow_pickle=True)
    f0, t, v = z["f0"], z["t"], z["voiced"]
    ok = v & np.isfinite(f0) & (f0 > 140)
    st = 12 * np.log2(f0[ok] / tonic) + 12        # 0 = middle Sa
    ax.scatter(t[ok], st, s=0.3, color=col, alpha=0.5, rasterized=True)
    if tag == "B":
        ax.set_yticks([-1, 0, 4, 7, 12], ["Ṇ", "S", "G", "P", "Ṡ"])
    else:
        ax.set_yticks([0, 3, 7, 12], ["S", "g", "P", "Ṡ"])
    ax.set_ylim(-3, 14); ax.set_title(raga, fontsize=8.5, loc="left"); ax.grid(axis="y", color=LIGHT, lw=0.5)
tt = np.arange(0, 300, 10) + 5
axs[2].plot(tt[:len(A["A"]["perc_share_10s"])], 100 * np.array(A["A"]["perc_share_10s"]), color=MUL, label="Track A")
axs[2].plot(tt[:len(A["B"]["perc_share_10s"])], 100 * np.array(A["B"]["perc_share_10s"]), color=BIH, label="Track B")
axs[2].set_ylabel("Percussive\nenergy (%)"); axs[2].set_xlabel("Time in the clip (seconds)"); axs[2].legend(fontsize=7, loc="upper left")
if A["A"]["perc_entry_s"]:
    axs[2].axvline(A["A"]["perc_entry_s"], color="black", ls="--", lw=0.8)
    axs[2].text(A["A"]["perc_entry_s"] + 3, 12, "tabla enters", fontsize=7)
plt.tight_layout(); save("fig_pitch_contour")

# 15. template distances
fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.6))
for ax, tag, col, raga in [(axs[0], "A", MUL, "Track A, Multani"), (axs[1], "B", BIH, "Track B, Bihag")]:
    d = A[tag]["jsd"]; ks = sorted(d, key=d.get)
    ax.barh(range(len(ks))[::-1], [d[k] for k in ks], color=[col] + [GREY] * (len(ks) - 1), height=0.6)
    ax.set_yticks(range(len(ks))[::-1], ks, fontsize=7); ax.set_xlabel("Jensen–Shannon divergence (lower = closer)".replace("–", " to ") if False else "JS divergence (lower is closer)")
    ax.set_title(raga, fontsize=8.5)
plt.tight_layout(); save("fig_templates")

# 16. final matching
fig, ax = plt.subplots(figsize=(4.2, 2.2))
f = R["final"]; n = f["n"]
vals = [100 * f["A_correct"] / n, 100 * f["B_correct"] / n, 100 * f["both"] / n]
ax.bar([0, 1, 2], vals, color=[MUL, BIH, "black"], width=0.55)
ax.plot([-0.4, 1.4], [50, 50], color=GREY, ls=":"); ax.plot([1.6, 2.4], [25, 25], color=GREY, ls=":")
ax.set_xticks([0, 1, 2], ["Track A to\nafternoon", "Track B to\nnight", "both\ncorrect"]); ax.set_ylabel(f"% of {n} listeners"); ax.set_ylim(0, 100)
save("fig_final")
print("figures done")
