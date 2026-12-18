"""Rhythm-guided P-wave decision (equations 2-7 of the article).

Input : P  class probabilities, array [leads, 4, samples] (background, P, QRS, T) at 250 Hz, mean of the ten networks
Output: P waves, conduction type of each P wave, QRS centres, result of the rhythm check, alarm
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d

LOW, HIGH = .03, .20        # decision level on the train of a confirmed rhythm, and elsewhere
MIN_RATIO = .5              # rhythm check
COST, RHO, EPS = 1.0, .07, .02
STEP = 5                    # 20-ms grid


def segments(mask, gap, shortest):
    """Runs of True: runs separated by fewer than `gap` samples are joined, short runs are dropped."""
    d = np.diff(np.r_[0, mask.astype(int), 0]); out = []
    for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1) - 1):
        if out and a - out[-1][1] - 1 < gap: out[-1][1] = b
        else: out.append([a, b])
    return [(a, b) for a, b in out if b - a + 1 >= shortest]


def qrs_centres(P):
    return np.array([(a + b) / 2 for a, b in segments(P.astype(np.float32).mean(0)[2] > .5, 10, 10)])


def evidence(P):
    return gaussian_filter1d(P.astype(np.float32).mean(0)[1], 3)


def qrs_zone(n, q):
    """Samples -60 to +68 ms around each QRS centre: a P wave there cannot be observed."""
    m = np.zeros(n, bool)
    for t in q: m[max(0, int(t) - 15):int(t) + 18] = True
    return m


def decode(e, q):
    """Most probable P train: positions, observable positions and PP interval (samples)."""
    r = np.log((e + EPS) / (np.median(e) + EPS)); r = np.where(maximum_filter1d(e, 25) == e, r, r - 1.0)
    m = qrs_zone(len(e), q); r = np.where(m, np.maximum(r, .75 * COST), r) - COST; cells = range(0, len(r) - STEP + 1, STEP)
    g = np.array([r[i:i + STEP].max() for i in cells]); at = np.array([i + int(r[i:i + STEP].argmax()) for i in cells]); n = len(g); best = (-1e9, None, None)
    for T in np.arange(20, 91, 2):                                    # PP interval 400-1800 ms
        lo, hi = int(T * .78), int(np.ceil(T * 1.22)); tau = np.arange(lo, hi + 1); pen = -.5 * ((tau - T) / (RHO * T)) ** 2
        V = np.full(n, -1e9); back = np.full(n, -1)
        for t in range(n):
            if t < hi: V[t] = g[t]
            ok = t - tau >= 0
            if ok.any():
                c = V[t - tau[ok]] + pen[ok]; j = int(c.argmax())
                if c[j] + g[t] > V[t]: V[t] = c[j] + g[t]; back[t] = t - tau[ok][j]
        t = n - hi + int(V[n - hi:].argmax())
        if V[t] > best[0]:
            path = [t]
            while back[path[-1]] >= 0: path.append(back[path[-1]])
            best = (V[t], path[::-1], T)
    train = at[best[1]]
    return train, ~m[train], best[2] * STEP


def rhythm_ratio(e, train, observable, v, on):
    """Mean evidence of the weak train positions over that of as many strongest peaks off the train."""
    s = train[observable].astype(int)
    if len(s) < 3: return 0.0
    m = np.array([e[max(0, i - 15):i + 16].max() for i in s]); weak = m[m < HIGH]
    if not len(weak): return np.inf
    off = np.sort(v[~on])[::-1][:len(weak)]
    return float((weak.mean() + .005) / ((off.mean() if len(off) else 0) + .005))


def conduction(p, q):
    """'non-conducted' if the next QRS comes more than 450 ms later or after the next P wave; 'open' after the last QRS."""
    out = []
    for i, t in enumerate(p):
        nx = q[q >= t + 15]
        out.append("open" if not len(nx) else "non-conducted" if nx[0] - t > 112 or (i + 1 < len(p) and p[i + 1] <= nx[0]) else "conducted")
    return out


def analyse(P):
    e, q = evidence(P), qrs_centres(P); pk = np.flatnonzero((maximum_filter1d(e, 25) == e) & (e > .02)); pk = pk[~qrs_zone(len(e), q)[pk]]; v = e[pk]
    train, observable, pp = decode(e, q); on = np.array([np.min(abs(train - t)) <= 15 for t in pk], bool); ratio = rhythm_ratio(e, train, observable, v, on)
    p = pk[v > np.where(on & (ratio >= MIN_RATIO), LOW, HIGH)].astype(float); c = conduction(p, q)
    return dict(p=p, conduction=c, qrs=q, ratio=ratio, rhythm_confirmed=bool(ratio >= MIN_RATIO), pp_interval_s=pp / 250, alarm=c.count("non-conducted") >= 2)
