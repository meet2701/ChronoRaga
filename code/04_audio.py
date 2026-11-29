"""Step 4: signal analysis of the two recordings.

Input : audio/TrackA.mp3 (Multani), audio/TrackB.mp3 (Bihag)
Output: results/audio.json, results/pitch_A.npz, results/pitch_B.npz
Run   : python code/04_audio.py   (takes a few minutes)
"""
import json
import numpy as np
import librosa

SR = 22050
HOP = 512
SWARAS = ["S", "r", "R", "g", "G", "M", "M'", "P", "d", "D", "n", "N"]
A = {}

# Note weight templates from Bhatkhande's descriptions (vadi and samvadi weighted 2,
# notes used only lightly 0.5). Lower case = komal, M' = tivra Ma.
def tmpl(d):
    v = np.zeros(12)
    for k, w in d.items():
        v[SWARAS.index(k)] = w
    return v / v.sum()

TEMPLATES = {
    "Multani (3 to 6 PM)": tmpl({"S": 2, "r": .5, "g": 1, "M'": 1, "P": 2, "d": .5, "N": 1}),
    "Bihag (9 PM to 12 AM)": tmpl({"S": 1, "R": .5, "G": 2, "M": 1, "M'": .3, "P": 1, "D": .5, "N": 2}),
    "Bilawal (6 to 9 AM)": tmpl({"S": 1, "R": 1, "G": 1, "M": 1, "P": 1, "D": 2, "N": 1}),
    "Todi (9 AM to 12 PM)": tmpl({"S": 1, "r": 1, "g": 1, "M'": 1, "P": .5, "d": 2, "N": 1}),
    "Purvi (6 to 9 PM)": tmpl({"S": 1, "r": 1, "G": 2, "M": .5, "M'": 1, "P": 1, "d": 1, "N": 2}),
    "Marwa (6 to 9 PM)": tmpl({"S": 1, "r": 2, "G": 1, "M'": 1, "D": 2, "N": 1}),
    "Yaman (6 to 9 PM)": tmpl({"S": 1, "R": 1, "G": 2, "M'": 1, "P": 1, "D": 1, "N": 2}),
    "Bhairav (6 to 9 AM)": tmpl({"S": 1, "r": 1, "G": 1, "M": 1, "P": 1, "d": 2, "N": 1}),
}

def jsd(p, q):
    p = p + 1e-12; q = q + 1e-12; p /= p.sum(); q /= q.sum(); m = (p + q) / 2
    kl = lambda a, b: np.sum(a * np.log2(a / b))
    return float(0.5 * kl(p, m) + 0.5 * kl(q, m))

def analyse(path, tag):
    y, sr = librosa.load(path, sr=SR, mono=True)
    out = {"duration_s": round(len(y) / sr, 1)}
    rms = librosa.feature.rms(y=y, hop_length=HOP)[0]
    out["rms_dbfs"] = round(float(20 * np.log10(np.sqrt(np.mean(y ** 2)) + 1e-12)), 2)
    out["peak_dbfs"] = round(float(20 * np.log10(np.max(np.abs(y)) + 1e-12)), 2)
    # pitch track of the melody (pYIN)
    f0, voiced, vprob = librosa.pyin(y, fmin=110, fmax=1400, sr=sr, frame_length=2048, hop_length=HOP)
    t = librosa.times_like(f0, sr=sr, hop_length=HOP)
    np.savez_compressed(f"results/pitch_{tag}.npz", f0=f0, voiced=voiced, t=t, rms=rms)
    good = voiced & (vprob > 0.7) & np.isfinite(f0) & (f0 > 140)  # 140 Hz floor keeps tabla strokes out
    out["voiced_pct"] = round(100 * float(good.mean()), 1)
    cents = 1200 * np.log2(f0[good] / 440.0)
    # tonic: the pitch class (10 cent bins) the melody dwells on most is treated as a candidate,
    # confirmed by the drone (chroma of the whole mix)
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=HOP * 4).mean(axis=1)
    out["chroma_mix"] = [round(float(c), 3) for c in chroma]
    return y, sr, f0, good, cents, t, out

res = {}
for tag, path in [("A", "audio/TrackA.mp3"), ("B", "audio/TrackB.mp3")]:
    res[tag] = analyse(path, tag)
    print(tag, "pitch done", flush=True)

# shared tonic search: both recordings are by the same artist on the same flute.
# For each candidate tonic (in 10 cent steps) fold the pitch into swaras and score the fit of
# Track A to Multani and Track B to Bihag; pick the tonic that also sits on a drone peak.
NOTE_NAMES = ["A", "A#", "B", "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#"]
def swara_hist(cents, tonic_c):
    rel = (cents - tonic_c) % 1200
    idx = np.round(rel / 100).astype(int) % 12
    h = np.bincount(idx, minlength=12).astype(float)
    return h / h.sum()

scores = []
for tc in np.arange(0, 1200, 10):
    hA = swara_hist(res["A"][4], tc); hB = swara_hist(res["B"][4], tc)
    scores.append((jsd(hA, TEMPLATES["Multani (3 to 6 PM)"]) + jsd(hB, TEMPLATES["Bihag (9 PM to 12 AM)"]), tc))
scores.sort()
best = scores[0][1]
# independent check: which pitch class does each track dwell on most (raw, 100 cent bins)
for tag in ["A", "B"]:
    raw = np.bincount(np.round(((res[tag][4] - best) % 1200) / 100).astype(int) % 12, minlength=12)
    res[tag][6]["most_dwelt_swara"] = SWARAS[int(np.argmax(raw))]
tonic_note = NOTE_NAMES[int(round(best / 100)) % 12]
A["tonic_cents_from_A440"] = int(best)
A["tonic_note"] = tonic_note
A["tonic_hz"] = round(float(440 * 2 ** (best / 1200)), 1)
# drone check: chroma bins are C, C#, ... ; locate tonic and fifth
chroma_names = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
for tag in ["A", "B"]:
    c = np.array(res[tag][6]["chroma_mix"]); top = np.argsort(c)[::-1][:3]
    res[tag][6]["chroma_top3"] = [chroma_names[i] for i in top]

for tag, raga in [("A", "Multani"), ("B", "Bihag")]:
    y, sr, f0, good, cents, t, out = res[tag]
    h = swara_hist(cents, best)
    out["swara_pct"] = {SWARAS[i]: round(100 * float(h[i]), 1) for i in range(12)}
    # first two minutes only (pure alap in both tracks)
    h2 = swara_hist(1200 * np.log2(f0[good & (t < 120)] / 440.0), best)
    out["swara_pct_first2min"] = {SWARAS[i]: round(100 * float(h2[i]), 1) for i in range(12)}
    out["jsd_first2min"] = {k: round(jsd(h2, v), 4) for k, v in TEMPLATES.items()}
    out["nearest_first2min"] = sorted(out["jsd_first2min"], key=out["jsd_first2min"].get)[:4]
    # low frequency share (50 to 180 Hz), where the bass drum of a tabla sits, per 10 s
    Sx = np.abs(librosa.stft(y, n_fft=4096, hop_length=1024)); fr = librosa.fft_frequencies(sr=sr, n_fft=4096)
    low = Sx[(fr > 50) & (fr < 180)].sum(0); tot = Sx.sum(0)
    tt = librosa.frames_to_time(np.arange(Sx.shape[1]), sr=sr, hop_length=1024)
    lows = [round(float(low[(tt >= w) & (tt < w + 10)].sum() / tot[(tt >= w) & (tt < w + 10)].sum()), 3) for w in range(0, int(len(y) / sr), 10)]
    out["low_share_10s"] = lows
    base = np.median(lows[:10])
    jump = [i * 10 for i, v in enumerate(lows) if v > 5 * base]
    out["perc_entry_s"] = jump[0] if jump else None
    out["jsd"] = {k: round(jsd(h, v), 4) for k, v in TEMPLATES.items()}
    out["nearest"] = sorted(out["jsd"], key=out["jsd"].get)[:4]
    # fine histogram (10 cent bins) for the figure
    fine = np.histogram((cents - best) % 1200, bins=120, range=(0, 1200))[0]
    out["fine_hist"] = (fine / fine.sum()).round(5).tolist()
    # how the raga unfolds: highest swara reached per 30 s window (in semitones above Sa)
    rel = (1200 * np.log2(f0 / (440 * 2 ** (best / 1200))))
    win = []
    for w0 in range(0, int(t[-1]), 30):
        m = (t >= w0) & (t < w0 + 30) & good
        if m.sum() > 20:
            win.append({"start": w0, "low": round(float(np.percentile(rel[m], 5) / 100), 1),
                        "high": round(float(np.percentile(rel[m], 95) / 100), 1),
                        "n_swaras": int(len(set(np.round(((rel[m]) % 1200) / 100).astype(int) % 12)))})
    out["unfolding"] = win
    # note rate: stable notes per minute (segments of at least 120 ms on one swara)
    q = np.where(good, np.round(rel / 100), np.nan)
    seg, last, run = 0, None, 0
    for v in q:
        if np.isnan(v):
            run = 0; continue
        if v == last:
            run += 1
            if run == int(0.12 * sr / HOP):
                seg += 1
        else:
            last, run = v, 1
    out["notes_per_min"] = round(seg / (len(y) / sr / 60), 1)
    # percussion check: harmonic/percussive separation, percussive share of energy per 10 s
    H, P = librosa.effects.hpss(y, margin=3.0)
    eH = librosa.feature.rms(y=H, hop_length=HOP)[0] ** 2; eP = librosa.feature.rms(y=P, hop_length=HOP)[0] ** 2
    share = []
    for w0 in range(0, int(len(y) / sr), 10):
        i0, i1 = int(w0 * sr / HOP), int((w0 + 10) * sr / HOP)
        share.append(round(float(eP[i0:i1].sum() / (eP[i0:i1].sum() + eH[i0:i1].sum())), 4))
    out["perc_share_10s"] = share
    out["perc_share_mean"] = round(float(np.mean(share)), 4)
    out["perc_share_max"] = round(float(np.max(share)), 4)
    # periodicity of percussive onsets (a tabla theka would give a clear tempo peak)
    onset = librosa.onset.onset_strength(y=P, sr=sr, hop_length=HOP)
    ac = librosa.autocorrelate(onset - onset.mean())
    ac = ac / ac[0]
    lags = np.arange(len(ac)) * HOP / sr
    band = (lags > 0.25) & (lags < 2.0)
    out["onset_ac_peak"] = round(float(ac[band].max()), 3)
    out["onset_ac_peak_lag_s"] = round(float(lags[band][np.argmax(ac[band])]), 3)
    out["onset_events_per_min"] = int(len(librosa.onset.onset_detect(onset_envelope=onset, sr=sr, hop_length=HOP)) / (len(y) / sr / 60))
    A[tag] = {k: v for k, v in out.items()}
    A[tag]["raga"] = raga

json.dump(A, open("results/audio.json", "w"), indent=1)
for tag in ["A", "B"]:
    print(tag, {k: A[tag][k] for k in ["duration_s", "rms_dbfs", "voiced_pct", "most_dwelt_swara", "chroma_top3", "swara_pct", "nearest", "notes_per_min", "perc_share_mean", "perc_share_max", "onset_ac_peak", "onset_ac_peak_lag_s", "onset_events_per_min"]})
    print(A[tag]["jsd"]); print(A[tag]["unfolding"])
print("tonic", A["tonic_note"], A["tonic_hz"])
