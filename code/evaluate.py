"""Recomputes the main results (Table 4 of the article) from the files in ../data.  python evaluate.py [first|second]"""
import json, sys; import numpy as np; from pathlib import Path
D = Path(__file__).resolve().parent.parent / "data"; J = lambda f: json.load(open(D / f, encoding="utf8")); which = sys.argv[1] if len(sys.argv) > 1 else "first"
L = [l for l in J(f"consensus_{which}_reading.json") if l["readable"]]; X = J("detections.json"); TOL = .148
def pair(ref, det):
    """One-to-one matching within the tolerance; returns the found reference P waves and the number of unmatched marks."""
    det = list(det); hit = []
    for r in ref:
        c = [abs(r - x) for x in det]; ok = bool(c) and min(c) <= TOL + 1e-9; hit.append(ok)
        if ok: det.pop(int(np.argmin(c)))
    return np.array(hit, bool), len(det)
def table(m):
    R = []
    for l in L:
        y = np.array([p["type"] for p in l["p_waves"]]); h, fp = pair([p["time_s"] for p in l["p_waves"]], X[m][l["record"]]); R.append([h[y == "non-conducted"].sum(), (y == "non-conducted").sum(), h[y == "conducted"].sum(), (y == "conducted").sum(), h.sum(), len(y), fp])
    return np.array(R, float)
def values(a):
    s = a.sum(0); se, ppv = 100 * s[4] / s[5], 100 * s[4] / (s[4] + s[6]); return np.array([100 * s[0] / s[1], 100 * s[2] / s[3], se, ppv, 2 * se * ppv / (se + ppv)])
rng = np.random.default_rng(11); B = [rng.integers(0, len(L), len(L)) for _ in range(10000)]; M = {m: table(m) for m in X}; ref = [values(M["proposed"][b]) for b in B]
print(f"{len(L)} recordings; sensitivity non-conducted / conducted / all, PPV, F1 (%)")
for m, a in M.items():
    b = np.array([values(a[i]) for i in B]); lo, hi = np.percentile(b, [2.5, 97.5], 0); d = np.percentile(np.array(ref)[:, 4] - b[:, 4], [2.5, 97.5]); v = values(a)
    print(f"{m:38s} {v[0]:5.1f} ({lo[0]:.1f}-{hi[0]:.1f}) {v[1]:5.1f} ({lo[1]:.1f}-{hi[1]:.1f}) {v[2]:5.1f} {v[3]:5.1f} {v[4]:5.1f}   proposed minus method, F1: {values(M['proposed'])[4] - v[4]:.1f} ({d[0]:.1f} to {d[1]:.1f})")
