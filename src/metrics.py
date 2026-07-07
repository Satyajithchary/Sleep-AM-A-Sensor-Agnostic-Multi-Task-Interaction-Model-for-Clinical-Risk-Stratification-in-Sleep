"""
Evaluation metrics: Pearson correlation, ROC-AUC, Harrell's C-index (with an
`sksurv`-backed fast path and a pure-numpy fallback), bootstrap confidence
intervals, and Kaplan-Meier curve estimation.
"""
from __future__ import annotations

import numpy as np

from .config import sksurv, _sksurv_cindex

def pearson_r(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 2 or np.std(a) < 1e-8 or np.std(b) < 1e-8:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def roc_auc(y, p):
    """Rank-based AUROC (Mann-Whitney), tie-aware; nan if one class absent."""
    y = np.asarray(y).astype(int)
    p = np.asarray(p, float)
    n_pos = int((y == 1).sum()); n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(p, kind="mergesort")
    ranks = np.empty(len(p), float)
    ranks[order] = np.arange(1, len(p) + 1)
    # average ranks within tied probability groups
    _, inv, cnt = np.unique(p, return_inverse=True, return_counts=True)
    csum = np.cumsum(cnt)
    avg = (csum - (cnt - 1) / 2.0)
    ranks = avg[inv]
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def concordance_index(risk, time, event):
    risk, time, event = np.asarray(risk, float), np.asarray(time, float), np.asarray(event, bool)
    if event.sum() == 0:
        return float("nan")
    if _sksurv_cindex is not None:
        try:
            return float(_sksurv_cindex(event, time, risk)[0])
        except Exception:
            pass
    num = den = 0.0
    for i in range(len(time)):
        if not event[i]:
            continue
        for j in range(len(time)):
            if time[j] > time[i]:
                den += 1
                num += 1.0 if risk[i] > risk[j] else (0.5 if risk[i] == risk[j] else 0.0)
    return num / den if den > 0 else float("nan")


def bootstrap_ci(fn, *arrays, n=1000, seed=0):
    point = fn(*arrays)
    if n <= 0:                       # fast path: point estimate only (per-epoch val)
        return float(point), float("nan"), float("nan")
    rng = np.random.default_rng(seed); N = len(arrays[0]); vals = []
    for _ in range(n):
        idx = rng.integers(0, N, N)
        try:
            v = fn(*[np.asarray(a)[idx] for a in arrays])
            if np.isfinite(v):
                vals.append(v)
        except Exception:
            pass
    if not vals:
        return point, float("nan"), float("nan")
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(point), float(lo), float(hi)


def kaplan_meier(time, event):
    time, event = np.asarray(time, float), np.asarray(event, int)
    order = np.argsort(time); time, event = time[order], event[order]
    surv = 1.0; ts, ss = [0.0], [1.0]
    for t in np.unique(time):
        n = int((time >= t).sum()); d = int(((time == t) & (event == 1)).sum())
        if n > 0 and d > 0:
            surv *= (1 - d / n)
        ts.append(float(t)); ss.append(float(surv))
    return np.array(ts), np.array(ss)


# ============================================================================
# 10. TRAIN / EVAL
# ============================================================================

