"""From a raw 12-lead ECG to the network probabilities used by rhythm_guided_decision.analyse (Sections 2.2 and 2.3 of the article).

x: array [12 leads, samples] in mV, 10 s, lead order I, II, III, aVR, aVL, aVF, V1-V6
"""
from fractions import Fraction
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from scipy.signal import butter, resample_poly, sosfiltfilt

FS, N, W = 250, 2500, 2048
SOS = butter(2, (.5, 40.), btype="bandpass", fs=FS, output="sos")


def block(a, b, k=9):
    return nn.Sequential(nn.Conv1d(a, b, k, padding=k // 2, bias=False), nn.BatchNorm1d(b), nn.ReLU(), nn.Conv1d(b, b, k, padding=k // 2, bias=False), nn.BatchNorm1d(b), nn.ReLU())


class UNet(nn.Module):
    """One lead in, four classes per sample out: background, P, QRS, T."""
    def __init__(self, ch=(8, 16, 32, 64, 64)):
        super().__init__(); n = len(ch)
        self.down = nn.ModuleList(block(a, b) for a, b in zip((1,) + ch[:-1], ch)); self.up = nn.ModuleList(nn.ConvTranspose1d(ch[i], ch[i - 1], 2, stride=2) for i in range(n - 1, 0, -1))
        self.merge = nn.ModuleList(block(2 * ch[i - 1], ch[i - 1]) for i in range(n - 1, 0, -1)); self.head = nn.Conv1d(ch[0], 4, 1)

    def forward(self, x):
        s = []
        for i, b in enumerate(self.down):
            x = b(x)
            if i < len(self.down) - 1: s.append(x); x = F.max_pool1d(x, 2)
        for u, b, k in zip(self.up, self.merge, reversed(s)): x = b(torch.cat([u(x), k], 1))
        return self.head(x)


def load_networks(folder=Path(__file__).resolve().parent.parent / "networks"):
    """The ten networks: five folds with QRS-independent training and five with combined training."""
    out = []
    for f in sorted(Path(folder).glob("*.npz")):
        m = UNet(); m.load_state_dict({k: torch.from_numpy(v) for k, v in np.load(f).items()}); out.append(m.eval())
    return out


def preprocess(x, fs):
    """250 Hz, 0.5-40 Hz zero-phase filter, median and interquartile range of each lead set to 0 and 1.349; first 10 s."""
    r = Fraction(FS, int(round(fs))).limit_denominator(1000); out = np.zeros((len(x), N), np.float32)
    for k, l in enumerate(np.nan_to_num(np.asarray(x, float))[:, :int(10 * fs)]):
        if fs != FS: l = resample_poly(l, r.numerator, r.denominator)
        l = sosfiltfilt(SOS, l); q = np.percentile(l, [75, 25]); s = (q[0] - q[1]) / 1.349
        if s < 1e-8: s = np.std(l) + 1e-8
        l = ((l - np.median(l)) / s)[:N]; out[k, :len(l)] = l
    return out


def probabilities(y, networks):
    """Mean class probabilities [12, 4, 2500]; two overlapping windows of 2048 samples with a Hann taper."""
    taper = np.hanning(W).astype(np.float32) + 1e-3; acc = np.zeros((len(y), 4, N), np.float32); w = np.zeros(N, np.float32)
    with torch.no_grad():
        for s in (0, N - W):
            b = torch.from_numpy(np.ascontiguousarray(y[:, s:s + W]))[:, None]; acc[:, :, s:s + W] += (sum(torch.softmax(m(b), 1) for m in networks) / len(networks)).numpy() * taper; w[s:s + W] += taper
    return acc / w
