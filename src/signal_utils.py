"""
Low-level signal processing, label-store lookups, and batch collation.

Everything here is pure/stateless (numpy/pandas helpers) or a thin
tensor-shape adapter used by the PyTorch `DataLoader` (`collate`,
`empty_signals`). No dataset classes live here -- see `datasets.py`.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch

from .config import LOG, Config, HUB_NAMES, pd

def anti_alias_downsample(x: np.ndarray, fs_in: float, fs_out: float) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64).ravel()
    if x.size == 0:
        return x.astype(np.float32)
    if abs(fs_in - fs_out) < 1e-6:
        return x.astype(np.float32)
    try:
        from scipy.signal import butter, filtfilt, resample_poly
        from math import gcd
        if fs_out < fs_in:
            wn = min(0.99, (fs_out / 2.0) / (fs_in / 2.0))
            b, a = butter(4, wn, btype="low")
            if len(x) > 12:
                x = filtfilt(b, a, x)
        g = gcd(int(round(fs_in)), int(round(fs_out))) or 1
        return resample_poly(x, int(round(fs_out)) // g, int(round(fs_in)) // g).astype(np.float32)
    except Exception:
        n_out = max(1, int(round(len(x) * fs_out / fs_in)))
        idx = np.linspace(0, len(x) - 1, n_out).astype(int)
        return x[idx].astype(np.float32)


def zscore(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, np.float64)
    m, s = np.nanmean(x), np.nanstd(x)
    if not np.isfinite(s) or s < 1e-6:
        s = 1.0
    return np.nan_to_num((x - m) / s, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def digits(s: str) -> str:
    m = re.findall(r"\d+", str(s))
    return max(m, key=len) if m else ""


def norm_id(s: str) -> str:
    """Lowercase, strip everything but alphanumerics (robust id matching key)."""
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def lookup_label(store: Dict[str, dict], pid: str) -> dict:
    """Tolerant id matching: raw, int, zero-stripped, digit-extracted."""
    if not store:
        return {}
    for key in (pid, digits(pid), digits(pid).lstrip("0")):
        if key in store:
            return store[key]
        try:
            ik = str(int(key))
            if ik in store:
                return store[ik]
        except Exception:
            pass
    return {}


def find_col(columns, candidates) -> Optional[str]:
    low = {c.lower(): c for c in columns}
    for cand in candidates:
        if cand.lower() in low:
            return low[cand.lower()]
    for cand in candidates:
        for lc, orig in low.items():
            if cand.lower() in lc:
                return orig
    return None


def read_concat_csv(files):
    """Read + concatenate CSV parts in memory. Handles parts where only the
    first carries a header (the OMOP `*_part00/part01` case)."""
    if pd is None or not files:
        return None
    files = sorted(files)
    frames, cols = [], None
    for i, f in enumerate(files):
        try:
            if i == 0:
                df = pd.read_csv(f, low_memory=False)
                cols = list(df.columns)
            else:
                head = pd.read_csv(f, nrows=1, header=None, low_memory=False)
                if cols is not None and head.shape[1] == len(cols):
                    df = pd.read_csv(f, header=None, names=cols, low_memory=False)
                    df = df[df.iloc[:, 0].astype(str) != str(cols[0])]
                else:
                    df = pd.read_csv(f, low_memory=False)
            frames.append(df)
        except Exception as e:
            LOG.warning("[csv] failed reading %s (%s)", Path(f).name, e)
    if not frames:
        return None
    try:
        return pd.concat(frames, ignore_index=True)
    except Exception as e:
        LOG.warning("[csv] concat failed (%s)", e)
        return frames[0]


def to_days(series):
    """Best-effort: numeric -> days as-is; datetime-like -> parsed."""
    if pd is None:
        return series
    s = pd.to_numeric(series, errors="coerce")
    if s.notna().mean() > 0.5:
        return s
    return pd.to_datetime(series, errors="coerce")


# ============================================================================
# 4. SAMPLE SCHEMA + COLLATE
# ============================================================================

def empty_signals(cfg: Config) -> Dict[str, torch.Tensor]:
    T = cfg.tokens_per_window
    out = {}
    for hub in HUB_NAMES:
        C, S = cfg.hub_specs[hub]["channels"], cfg.samples_per_token(hub)
        out[hub] = torch.zeros(C, T, S, dtype=torch.float32)
    return out


SAMPLE_KEYS = ["presence", "ahi", "age", "events", "surv_time", "surv_event",
               "surv_mask", "has_ahi", "has_age", "has_events", "has_disease"]


def collate(batch: List[dict]) -> dict:
    out = {"signals": {}, "meta": [b["meta"] for b in batch]}
    for hub in HUB_NAMES:
        out["signals"][hub] = torch.stack([b["signals"][hub] for b in batch], 0)
    for key in SAMPLE_KEYS:
        out[key] = torch.stack([b[key] for b in batch], 0)
    return out


# ============================================================================
# 5. DATASETS
# ============================================================================

