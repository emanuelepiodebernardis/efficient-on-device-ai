"""Channel equalization with no run-time cost.

For a matrix W fed by x, W x = (W diag(s)) (x / s). The division is absorbed by something the runtime
already multiplies by: the RMSNorm gain in front of q/k/v and gate/up, or the row scales of up_proj in
front of down_proj. s is picked per site from a small family by minimizing the predicted output noise
(activation rounding with one scale per token, plus weight rounding), on calibration text only.
"""
import numpy as np

GRID = [(a, b) for a in (0, .25, .5, .75, 1) for b in (0, .25, .5, .75, 1)]


def noise(X, Ws, s, wbits, wide):
    x = X / s
    act = (np.abs(x).max(1) ** 2).mean() / (16256 if wide else 127) ** 2
    e2, out = (x ** 2).mean(0), 0.0
    for W in Ws:
        w = W * s
        if wbits == 4:
            v = np.abs(w).reshape(len(w), -1, 32).max(2) / 7
            wn = (v ** 2 @ e2.reshape(-1, 32).sum(1)).sum()
        else:
            wn = ((np.abs(w).max(1) / 127) ** 2).sum() * e2.sum()
        out += act * (w ** 2).sum() + wn
    return out


def choose(X, Ws, wbits, wide):
    """X: (tokens, channels) calibration inputs; returns s with geometric mean 1, and predicted noise ratio"""
    X = X.astype(np.float64)
    a = np.sqrt(((X / np.maximum(np.abs(X).max(1, keepdims=True), 1e-9)) ** 2).mean(0)) + 1e-9
    w = np.sqrt(sum((W.astype(np.float64) ** 2).sum(0) for W in Ws)) + 1e-9
    base = noise(X, Ws, np.ones_like(a), wbits, wide)
    best, bn = np.ones_like(a), base
    for p, q in GRID:
        s = a ** p / w ** q
        s = np.clip(s / np.exp(np.log(s).mean()), 1 / 64, 64)
        n = noise(X, Ws, s, wbits, wide)
        if n < bn:
            best, bn = s, n
    return best, bn / base

