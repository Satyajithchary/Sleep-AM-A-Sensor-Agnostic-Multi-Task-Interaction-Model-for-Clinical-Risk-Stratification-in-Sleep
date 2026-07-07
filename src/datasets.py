"""
PyTorch `Dataset` classes for every integrated cohort, plus dataset assembly.

Each cohort dataset lazily decodes one 300 s window at a time (or serves it
from the window cache built by `caching.preprocess_cache`), maps its raw
channels onto the four physiological hubs (`config.HUB_NAMES`), and attaches
whatever labels its cohort provides (AHI, age, respiratory events, per-disease
survival) via the parsers in `label_parsers.py`. `build_datasets` wires all
available cohorts into one `ConcatDataset`, and `split_dataset` performs a
subject-level 70/15/15 split.

  * `SyntheticSleepDataset` -- deterministic random data for `--smoke` runs.
  * `_RealDataset`          -- shared base: cache-or-decode + sample assembly.
  * `_EDFDataset`           -- shared base for the four PSG (EDF-backed) cohorts.
  * `StanfordHSPDataset`, `SHHSDataset`, `MESADataset`, `MrOSDataset`
  * `DreemDataset`          -- headband tier (.h5).
  * `MichiganDataset`       -- consumer watch tier (PhysioNet Walch set).
  * `MesaActigraphyDataset` -- consumer watch tier (motion-only).
"""
from __future__ import annotations

import math
import os
import random
import re
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
from torch.utils.data import Dataset, ConcatDataset, Subset

from .config import (
    LOG, Paths, Config, HUB_NAMES, N_HUBS, DEVICE_HUBS, N_DISEASES,
    mne, h5py, pd, map_channel,
)
from .signal_utils import (
    zscore, anti_alias_downsample, empty_signals,
    lookup_label, find_col, digits, norm_id,
)
from .caching import cache_window_path, _parsed_cache_path
from .label_parsers import (
    find_dataset_csv, parse_caisr_raw, caisr_events_for_window,
    load_bdsp_master, build_stanford_omop_store, build_shhs_store,
    build_tabular_store, parse_ahi_from_xml, parse_nsrr_event_intervals,
    nsrr_events_for_window,
)
from .reporting import report_datasets

class SyntheticSleepDataset(Dataset):
    """Always-available fallback / smoke dataset with mild signal->label signal."""

    def __init__(self, cfg, n, tier="psg", seed=0):
        self.cfg, self.n, self.tier = cfg, n, tier
        self.present_hubs = set(DEVICE_HUBS[tier])
        self.rng = np.random.default_rng(seed)
        self.health = self.rng.normal(0, 1, size=n).astype(np.float32)

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        cfg, T, h = self.cfg, self.cfg.tokens_per_window, float(self.health[i])
        signals = empty_signals(cfg); presence = torch.zeros(N_HUBS)
        rdi = max(0.0, self.rng.normal(15 + 8 * h, 8))
        for hi, hub in enumerate(HUB_NAMES):
            if hub not in self.present_hubs:
                continue
            presence[hi] = 1.0
            C, S = cfg.hub_specs[hub]["channels"], cfg.samples_per_token(hub)
            base = self.rng.normal(0, 1, size=(C, T, S)).astype(np.float32)
            t = np.linspace(0, 2 * np.pi * cfg.token_seconds, S)
            if hub == "cardiac":
                base += 0.6 * np.sin(t * (1 + 0.02 * h))[None, None, :]
            if hub == "respiratory":
                base += 0.8 * np.sin(t * 0.25)[None, None, :]
                base *= (1 - 0.4 * (self.rng.random((1, T, 1)) < rdi / 120))
            if hub == "brain":
                base += 0.3 * np.sin(t * (8 + 4 * abs(h)))[None, None, :]
            signals[hub] = torch.from_numpy(base)
        ahi = float(np.clip(rdi, 0, 120))
        age = float(np.clip(50 + 12 * h + self.rng.normal(0, 5), 18, 95))
        ev_p = float(np.clip(rdi / 120, 0.02, 0.6))
        events = self.rng.choice([0, 1, 2], size=T, p=[1 - ev_p, ev_p * 0.6, ev_p * 0.4])
        st, se = np.zeros(N_DISEASES, np.float32), np.zeros(N_DISEASES, np.float32)
        for d in range(N_DISEASES):
            lin = 0.5 * h + 0.3 * (ahi - 15) / 15 + self.rng.normal(0, 0.4)
            hazard = math.exp(float(np.clip(lin, -4, 4)))
            tt, cc = self.rng.exponential(2000 / hazard), self.rng.exponential(2500)
            st[d], se[d] = (tt, 1.0) if tt <= cc else (cc, 0.0)
        return {
            "signals": signals, "presence": presence,
            "ahi": torch.tensor(ahi), "age": torch.tensor(age),
            "events": torch.from_numpy(events).long(),
            "surv_time": torch.from_numpy(st), "surv_event": torch.from_numpy(se),
            "surv_mask": torch.ones(N_DISEASES),
            "has_ahi": torch.tensor(1.0), "has_age": torch.tensor(1.0),
            "has_events": torch.tensor(1.0), "has_disease": torch.tensor(1.0),
            "meta": {"dataset": "synthetic", "tier": self.tier, "pid": f"syn{i}"},
        }



class _RealDataset(Dataset):
    """Base: holds index + label store, materializes windows lazily, and builds
    the standard sample dict (padding/trimming channels & time to spec)."""

    def _key_for_index(self, i):
        """Cache key for window i (must match the key used in __getitem__)."""
        e = self.index[i]
        if isinstance(e, (tuple, list)):
            if len(e) >= 4:                       # EDF/Stanford: (f, pid, ann, start)
                return f"{e[1]}__{e[3]}"
            if len(e) >= 2:                       # (f, pid) / (f, sid)
                return str(e[1])
            return str(e[0])
        return str(e)

    def _cache_hit(self, i):
        cf = cache_window_path(self.cfg, self.name, self._key_for_index(i))
        return cf is not None and cf.exists()

    def _signals_cached(self, key, builder):
        """Return per-hub raw arrays, caching the decoded result to a small npz
        so EDF/h5/txt is decoded only once across all epochs."""
        cf = cache_window_path(self.cfg, self.name, key)
        if cf is not None and cf.exists():
            try:
                with np.load(cf) as z:
                    return {h: z[h].astype(np.float32) for h in z.files}
            except Exception:
                pass
        sig = builder()
        if cf is not None and sig:
            try:
                cf.parent.mkdir(parents=True, exist_ok=True)
                tmp = cf.parent / (cf.stem + ".tmp.npz")   # ends in .npz (no re-append)
                np.savez_compressed(tmp, **{h: np.asarray(v, np.float16) for h, v in sig.items()})
                os.replace(tmp, cf)
            except Exception:
                pass
        return sig

    def __init__(self, cfg, tier, name):
        self.cfg, self.tier, self.name = cfg, tier, name
        self.present_hubs = set(DEVICE_HUBS[tier])
        self.index: List[tuple] = []
        self.labels: Dict[str, dict] = {}
        try:
            self._scan()
        except Exception as e:
            LOG.warning("[%s] scan failed (%s) -> skipping", name, e)
            self.index = []
        if cfg.max_per_dataset is not None:
            self.index = self.index[: cfg.max_per_dataset]
        LOG.info("[%s] %d windows (tier=%s, labels for %d ids)",
                 name, len(self.index), tier, len(self.labels))

    def __len__(self):
        return len(self.index)

    def _scan(self):
        raise NotImplementedError

    def _make_sample(self, sig_arrays, pid, lab=None):
        cfg, T = self.cfg, self.cfg.tokens_per_window
        signals, presence = empty_signals(cfg), torch.zeros(N_HUBS)
        for hi, hub in enumerate(HUB_NAMES):
            arr = sig_arrays.get(hub)
            if arr is None or np.asarray(arr).size == 0:
                continue
            arr = np.asarray(arr, np.float32)
            if arr.ndim == 1:
                arr = arr[None, :]
            C, S = cfg.hub_specs[hub]["channels"], cfg.samples_per_token(hub)
            need = T * S
            if arr.shape[0] < C:
                arr = np.vstack([arr, np.zeros((C - arr.shape[0], arr.shape[1]), np.float32)])
            arr = arr[:C]
            if arr.shape[1] < need:
                arr = np.pad(arr, ((0, 0), (0, need - arr.shape[1])))
            arr = arr[:, :need]
            arr = np.stack([zscore(ch) for ch in arr], 0)
            signals[hub] = torch.from_numpy(arr.reshape(C, T, S).astype(np.float32))
            presence[hi] = 1.0

        lab = lab or {}
        ahi = float(lab.get("ahi", 0.0)); has_ahi = 1.0 if lab.get("ahi") is not None else 0.0
        age = float(lab.get("age", 0.0)); has_age = 1.0 if lab.get("age") is not None else 0.0
        ev = lab.get("events")
        if ev is not None:
            ev = np.asarray(ev, np.int64)
            if len(ev) < T:
                ev = np.pad(ev, (0, T - len(ev)))
            events = torch.from_numpy(ev[:T].astype(np.int64)); has_events = 1.0
        else:
            events = torch.zeros(T, dtype=torch.long); has_events = 0.0
        st = lab.get("surv_time"); se = lab.get("surv_event"); sm = lab.get("surv_mask")
        if st is not None:
            surv_time = torch.tensor(np.asarray(st, np.float32))
            surv_event = torch.tensor(np.asarray(se, np.float32))
            surv_mask = torch.tensor(np.asarray(sm, np.float32))
            has_disease = 1.0 if float(surv_mask.sum()) > 0 else 0.0
        else:
            surv_time = torch.zeros(N_DISEASES); surv_event = torch.zeros(N_DISEASES)
            surv_mask = torch.zeros(N_DISEASES); has_disease = 0.0
        return {
            "signals": signals, "presence": presence,
            "ahi": torch.tensor(ahi), "age": torch.tensor(age),
            "events": events,
            "surv_time": surv_time, "surv_event": surv_event, "surv_mask": surv_mask,
            "has_ahi": torch.tensor(has_ahi), "has_age": torch.tensor(has_age),
            "has_events": torch.tensor(has_events), "has_disease": torch.tensor(has_disease),
            "meta": {"dataset": self.name, "tier": self.tier, "pid": pid},
        }

    def _empty_item(self, pid):
        return self._make_sample({}, pid, lookup_label(self.labels, pid))


# ---- shared EDF reader -----------------------------------------------------

_EDF_DUR_CACHE: Dict[str, Optional[float]] = {}


def edf_duration_seconds(path) -> Optional[float]:
    """Recording length in seconds, read from the EDF header only (cached)."""
    p = str(path)
    if p in _EDF_DUR_CACHE:
        return _EDF_DUR_CACHE[p]
    d = None
    if mne is not None:
        try:
            raw = mne.io.read_raw_edf(path, preload=False, verbose="ERROR")
            d = raw.n_times / float(raw.info["sfreq"])
        except Exception:
            d = None
    _EDF_DUR_CACHE[p] = d
    return d


_EDF_FULL_CACHE = {"path": None, "sf": None, "data": None, "names": None}


def _load_edf_full(path):
    """Load+cache the full EDF (LRU of 1). Grouped/sequential window access then
    decodes each file ONCE instead of re-opening per window (HDD-friendly)."""
    global _EDF_FULL_CACHE
    if _EDF_FULL_CACHE["path"] == str(path):
        return _EDF_FULL_CACHE
    raw = mne.io.read_raw_edf(path, preload=True, verbose="ERROR")
    _EDF_FULL_CACHE = {"path": str(path), "sf": float(raw.info["sfreq"]),
                       "data": raw.get_data(), "names": list(raw.ch_names)}
    return _EDF_FULL_CACHE


def read_edf_signals(path, cfg, present_hubs, start_sec=0) -> Dict[str, np.ndarray]:
    """Return per-hub arrays for the [start, start+window] slice."""
    if mne is None:
        return {}
    full = _load_edf_full(path)
    sf, data, names = full["sf"], full["data"], full["names"]
    n = int(cfg.window_seconds * sf)
    s0 = int(float(start_sec) * sf)
    if s0 + n > data.shape[1]:
        s0 = max(0, data.shape[1] - n)
    buckets: Dict[str, List[np.ndarray]] = {}
    for ci, nm in enumerate(names):
        hub = map_channel(nm)
        if hub is None or hub not in present_hubs:
            continue
        seg = anti_alias_downsample(data[ci, s0:s0 + n], sf, cfg.hub_specs[hub]["fs"])
        buckets.setdefault(hub, []).append(seg)
    out = {}
    for h, segs in buckets.items():
        L = min(len(s) for s in segs)
        out[h] = np.stack([s[:L] for s in segs], 0)
    return out


class _EDFDataset(_RealDataset):
    """Generic EDF dataset: subclass sets self.psg_dir, self.labels, optional
    self.ahi_xml_dir and pid parser."""
    psg_dir: Optional[Path] = None
    ahi_xml_dir: Optional[Path] = None

    def _pid_from(self, edf_path: Path) -> str:
        return edf_path.stem

    def _discover(self):
        if self.psg_dir is None:
            return []
        return sorted(self.psg_dir.glob("**/*.edf")) + sorted(self.psg_dir.glob("**/*.EDF"))

    def _build_ann_index(self):
        """Map digit-id -> annotation xml path (built once). Override if needed."""
        self._ann_by_id = {}
        if self.ahi_xml_dir is None:
            return
        for x in list(self.ahi_xml_dir.glob("**/*.xml")) + list(self.ahi_xml_dir.glob("**/*.XML")):
            self._ann_by_id.setdefault(digits(x.stem), x)

    def _find_annotation(self, edf_path, pid):
        d = digits(pid)
        return self._ann_by_id.get(d) or self._ann_by_id.get(d.lstrip("0"))

    def _nsrr(self, ann):
        """(intervals, ahi) for an NSRR annotation XML; parsed once, cached in
        RAM and on disk so the XML is never re-parsed per window/worker/epoch."""
        key = str(ann)
        c = getattr(self, "_nsrr_cache", None)
        if c is None:
            c = self._nsrr_cache = {}
        if key in c:
            return c[key]
        pc = _parsed_cache_path(self.cfg, "nsrr", ann)
        if pc is not None and pc.exists():
            try:
                with np.load(pc) as z:
                    iv = z["iv"]; a = float(z["ahi"])
                iv = [(float(x[0]), float(x[1])) for x in iv] if len(iv) else []
                res = (iv, None if np.isnan(a) else a); c[key] = res
                return res
            except Exception:
                pass
        iv = parse_nsrr_event_intervals(ann)
        a = parse_ahi_from_xml(ann)
        if pc is not None:
            try:
                pc.parent.mkdir(parents=True, exist_ok=True)
                arr = np.asarray(iv, np.float32) if iv else np.zeros((0, 2), np.float32)
                tmp = pc.parent / (pc.stem + ".tmp.npz")
                np.savez(tmp, iv=arr, ahi=np.float32(a if a is not None else np.nan))
                os.replace(tmp, pc)
            except Exception:
                pass
        res = (iv, a); c[key] = res
        return res

    def _window_starts(self, edf_path):
        if not self.cfg.sliding_windows:
            return [0]
        dur = edf_duration_seconds(edf_path)
        if dur is None or dur < self.cfg.window_seconds:
            return [0]
        stride = max(1, self.cfg.window_stride_seconds)
        starts, s = [], 0
        while s + self.cfg.window_seconds <= dur and len(starts) < self.cfg.max_windows_per_record:
            starts.append(int(s)); s += stride
        return starts or [0]

    def _scan_edf(self):
        if mne is None:
            LOG.warning("[%s] mne not installed -> skipping (pip install mne)", self.name); return
        self._build_ann_index()
        recs = [f for f in self._discover()
                if not f.name.startswith("._") and "__MACOSX" not in f.parts]
        matched = 0
        for ri, f in enumerate(recs):
            pid = self._pid_from(f)
            ann = self._find_annotation(f, pid)
            if ann is not None:
                matched += 1
            for start in self._window_starts(f):
                self.index.append((f, pid, ann, start))
            if self.cfg.sliding_windows and (ri + 1) % 500 == 0:
                LOG.info("[%s] scanned %d/%d recordings -> %d windows so far",
                         self.name, ri + 1, len(recs), len(self.index))
        n_rec = len(recs)
        self.expects_annotation = self.ahi_xml_dir is not None
        self.cov = {"n_records": n_rec, "n_signal": len(self.index),
                    "ann_matched": matched, "ann_missing": n_rec - matched}
        if self.expects_annotation:
            LOG.info("[%s] annotation match: %d/%d records have xml (%d missing); windows=%d",
                     self.name, matched, n_rec, n_rec - matched, len(self.index))

    def __getitem__(self, i):
        f, pid, ann, start = self.index[i]
        try:
            sig = self._signals_cached(
                f"{pid}__{start}",
                lambda: read_edf_signals(f, self.cfg, self.present_hubs, start_sec=start))
            lab = dict(lookup_label(self.labels, pid))
            if ann is not None:
                iv, ahi = self._nsrr(ann)
                if lab.get("ahi") is None and ahi is not None:
                    lab["ahi"] = ahi
                lab["events"] = nsrr_events_for_window(iv, start, self.cfg)
            return self._make_sample(sig, pid, lab)
        except Exception as e:
            LOG.warning("[%s] failed on %s (%s)", self.name, getattr(f, "name", f), e)
            return self._make_sample({}, pid, dict(lookup_label(self.labels, pid)))


class StanfordHSPDataset(_EDFDataset):
    def __init__(self, cfg, paths: Paths):
        self.paths = paths
        self.subj2age = {}
        self.subj2person = {}
        self._omop_keys = set()
        self.cov = {}
        self._caisr_cache = {}
        super().__init__(cfg, tier="psg", name="Stanford")

    def _pid_from(self, edf_path: Path) -> str:
        m = re.search(r"sub-([A-Za-z0-9]+)", str(edf_path))
        return m.group(1) if m else edf_path.stem

    def _subject_forms(self, pid):
        return {norm_id(pid), norm_id("sub-" + pid), norm_id(pid.replace("sub-", "")),
                "d" + digits(pid)}

    def _scan(self):
        self.psg_dir = self.paths.resolve("stanford_psg")
        if self.psg_dir is None:
            LOG.warning("[Stanford] PSG dir not found -> skipping"); return
        if mne is None:
            LOG.warning("[Stanford] mne not installed -> skipping (pip install mne)"); return
        omop = self.paths.resolve("stanford_omop")
        if omop is not None:
            self.labels = build_stanford_omop_store(omop, cfg=self.cfg)
        self.subj2age, self.subj2person = load_bdsp_master(self.paths.base)
        self._omop_keys = set(self.labels.keys())

        recs = [f for f in self._discover()
                if not f.name.startswith("._") and "__MACOSX" not in f.parts]
        cov = {"n_records": 0, "caisr": 0, "age": 0, "omop": 0}
        self._caisr_edf = {}          # caisr csv path -> recording (for duration)
        sample_subj, sample_master = [], list(self.subj2age.keys())[:3]
        for ri, f in enumerate(recs):
            pid = self._pid_from(f)
            if len(sample_subj) < 3:
                sample_subj.append(pid)
            caisr = next(f.parent.glob("*caisr_annotations.csv"), None)
            cov["n_records"] += 1
            if caisr is not None:
                self._caisr_edf[str(caisr)] = f
            if caisr is not None:
                cov["caisr"] += 1
            forms = self._subject_forms(pid)
            person = self._person_for(pid)
            if any(k in self.subj2age for k in forms) or (person and
                    lookup_label(self.labels, person).get("age") is not None):
                cov["age"] += 1
            if person and lookup_label(self.labels, person):
                cov["omop"] += 1
            for start in self._window_starts(f):
                self.index.append((f, pid, caisr, start))
            if (ri + 1) % 500 == 0:
                LOG.info("[Stanford] scanned %d/%d recordings -> %d windows so far",
                         ri + 1, len(recs), len(self.index))
        self.cov = cov
        self.cov.update({"n_signal": len(self.index), "ann_matched": cov["caisr"],
                         "ann_missing": cov["n_records"] - cov["caisr"]})
        self.expects_annotation = True
        LOG.info("[Stanford] CAISR match: %d/%d records (%d missing) -> %d windows; "
                 "age matched=%d, omop-disease matched=%d",
                 cov["caisr"], cov["n_records"], cov["n_records"] - cov["caisr"],
                 len(self.index), cov["age"], cov["omop"])
        if cov["age"] == 0 or cov["omop"] == 0:
            LOG.warning("[Stanford] LABEL JOIN MISS. sample subject ids=%s ; sample "
                        "master keys=%s. If these don't correspond, send me 2-3 "
                        "BidsFolder values from bdsp_psg_master and I will fix the join.",
                        sample_subj, sample_master)

    def _caisr(self, path):
        """(ahi, resp_array) for a CAISR file; cached in RAM and on disk so the
        CSV is parsed only once ever (not per window / per worker / per epoch)."""
        key = str(path)
        if key in self._caisr_cache:
            return self._caisr_cache[key]
        pc = _parsed_cache_path(self.cfg, "caisr", path)
        if pc is not None and pc.exists():
            try:
                with np.load(pc) as z:
                    a = float(z["ahi"]); a = None if np.isnan(a) else a
                    res = (a, z["resp"])
                self._caisr_cache[key] = res
                return res
            except Exception:
                pass
        dur = None
        ef = getattr(self, "_caisr_edf", {}).get(key)
        if ef is not None:
            dur = edf_duration_seconds(ef)
        res = parse_caisr_raw(path, duration_sec=dur)
        if pc is not None and res[1] is not None:
            try:
                pc.parent.mkdir(parents=True, exist_ok=True)
                tmp = pc.parent / (pc.stem + ".tmp.npz")
                np.savez_compressed(
                    tmp, ahi=np.float32(res[0] if res[0] is not None else np.nan),
                    resp=np.asarray(res[1], np.int8))
                os.replace(tmp, pc)
            except Exception:
                pass
        self._caisr_cache[key] = res
        return res

    def _person_for(self, pid):
        forms = self._subject_forms(pid)
        p = next((self.subj2person[k] for k in forms if k in self.subj2person), None)
        if p and p in self._omop_keys:
            return p
        # The patient number embedded in the BIDS subject IS the OMOP person_id:
        #   sub-I0002150000024 -> site 'I0002' + person_id '150000024'
        cands = []
        m = re.match(r"^[A-Za-z]\d{4}(\d+)$", str(pid))   # strip a SITE code (letter+4 digits)
        if m:
            cands.append(m.group(1))
        d = digits(pid)
        for L in (10, 9, 8, 7):
            if len(d) >= L:
                cands.append(d[-L:])
        for c in cands:
            for k in (c, c.lstrip("0")):
                if k in self._omop_keys:
                    return k
        return p

    def __getitem__(self, i):
        f, pid, caisr, start = self.index[i]
        try:
            sig = self._signals_cached(
                f"{pid}__{start}",
                lambda: read_edf_signals(f, self.cfg, self.present_hubs, start_sec=start))
            lab = {}
            person = self._person_for(pid)
            if person:
                lab.update(dict(lookup_label(self.labels, person)))
            forms = self._subject_forms(pid)
            for k in forms:
                if k in self.subj2age:
                    lab["age"] = self.subj2age[k]; break
            if "age" not in lab and person:
                pl = lookup_label(self.labels, person)
                if pl.get("age") is not None:
                    lab["age"] = pl["age"]
            if caisr is not None:
                ahi, resp = self._caisr(caisr)
                if ahi is not None:
                    lab["ahi"] = ahi
                if resp is not None:
                    lab["events"] = caisr_events_for_window(resp, start, self.cfg)
            return self._make_sample(sig, pid, lab)
        except Exception as e:
            LOG.warning("[Stanford] failed on %s (%s)", getattr(f, "name", f), e)
            return self._make_sample({}, pid, {})


class SHHSDataset(_EDFDataset):
    def __init__(self, cfg, paths: Paths):
        self.paths = paths
        super().__init__(cfg, tier="psg", name="SHHS")

    def _scan(self):
        root = self.paths.resolve("shhs")
        if root is None:
            LOG.warning("[SHHS] dir not found -> skipping"); return
        self.psg_dir = next((p for p in [root / "PSG", root / "polysomnography",
                                         root] if p.exists()), root)
        self.ahi_xml_dir = next((p for p in [root / "Annotations",
                                root / "polysomnography", root] if p.exists()), None)
        base = self.paths.base
        csv = find_dataset_csv(
            [root, Path(base) / "shhs" / "datasets", Path(base) / "shhs",
             Path(base) / "SHHS" / "datasets"],
            ["*cvd*summary*.csv", "*cvd*.csv", "*outcome*.csv"])
        if csv:
            LOG.info("[SHHS] outcomes csv: %s", csv)
            self.labels = build_shhs_store(csv)
        else:
            LOG.warning("[SHHS] no cvd-summary csv found -> AHI from XML only, no survival")
        self._scan_edf()


class MESADataset(_EDFDataset):
    def __init__(self, cfg, paths: Paths):
        self.paths = paths
        super().__init__(cfg, tier="psg", name="MESA")

    def _scan(self):
        root = self.paths.resolve("mesa")
        if root is None:
            LOG.warning("[MESA] dir not found -> skipping"); return
        self.psg_dir = next((p for p in [root / "PSG", root / "polysomnography",
                                         root] if p.exists()), root)
        self.ahi_xml_dir = next((p for p in [root / "Annotations",
                                root / "polysomnography"] if p.exists()), None)
        base = self.paths.base
        csv = find_dataset_csv(
            [Path(base) / "mesa" / "datasets", Path(base) / "mesa",
             Path(base) / "MESA" / "datasets", root],
            ["*mesa-sleep-dataset*.csv", "*harmonized*.csv"],
            exclude=["Actigraphy", "actigraphy"])
        if csv:
            LOG.info("[MESA] dataset csv: %s", csv)
            self.labels = build_tabular_store(csv, dataset="mesa")
        else:
            LOG.warning("[MESA] no dataset csv found -> signals only (no AHI/age)")
        self._scan_edf()


class MrOSDataset(_EDFDataset):
    def __init__(self, cfg, paths: Paths):
        self.paths = paths
        super().__init__(cfg, tier="psg", name="MrOS")

    def _scan(self):
        root = self.paths.resolve("mros")
        if root is None:
            LOG.warning("[MrOS] dir not found -> skipping"); return
        self.psg_dir = next((p for p in [root / "PSG", root / "polysomnography",
                                         root] if p.exists()), root)
        self.ahi_xml_dir = next((p for p in [root / "Annotations"] if p.exists()), None)
        base = self.paths.base
        csv = find_dataset_csv(
            [root, Path(base) / "mros" / "datasets", Path(base) / "mros",
             Path(base) / "MrOS" / "datasets"],
            ["*visit1*dataset*.csv", "*mros*dataset*.csv", "mros*.csv"])
        if csv:
            LOG.info("[MrOS] dataset csv: %s", csv)
            self.labels = build_tabular_store(csv, dataset="mros")
        else:
            LOG.warning("[MrOS] no dataset csv found -> signals only (no AHI/age)")
        self._scan_edf()


class DreemDataset(_RealDataset):
    def __init__(self, cfg, paths: Paths):
        self.paths = paths
        super().__init__(cfg, tier="headband", name="Dreem")

    def _scan(self):
        if h5py is None:
            LOG.warning("[Dreem] h5py not installed -> skipping"); return
        root = self.paths.resolve("dreem")
        if root is None:
            LOG.warning("[Dreem] dir not found -> skipping"); return
        for f in sorted(root.glob("**/*.h5")) + sorted(root.glob("**/*.hdf5")):
            # skip macOS resource forks: __MACOSX/ dirs and ._ prefixed files
            if "__MACOSX" in f.parts or f.name.startswith("._"):
                continue
            self.index.append((f, f.stem))
        self.cov = {"n_signal": len(self.index)}

    def __getitem__(self, i):
        f, pid = self.index[i]
        def _build():
            sig: Dict[str, List[np.ndarray]] = {}
            with h5py.File(f, "r") as hf:
                def walk(name, obj):
                    if isinstance(obj, h5py.Dataset) and obj.ndim >= 1:
                        hub = map_channel(name.split("/")[-1]) or map_channel(name)
                        if hub and hub in self.present_hubs:
                            arr = np.asarray(obj).astype(np.float32).ravel()
                            fs = 250 if hub in ("brain", "cardiac") else 50  # >>> CONFIRM Dreem fs
                            sig.setdefault(hub, []).append(
                                anti_alias_downsample(arr, fs, self.cfg.hub_specs[hub]["fs"]))
                hf.visititems(walk)
            merged = {}
            for h, segs in sig.items():
                L = min(len(s) for s in segs); merged[h] = np.stack([s[:L] for s in segs], 0)
            return merged
        try:
            return self._make_sample(self._signals_cached(pid, _build), pid, {})
        except Exception as e:
            LOG.warning("[Dreem] failed on %s (%s)", f.name, e)
            return self._empty_item(pid)


class MichiganDataset(_RealDataset):
    """PhysioNet Walch 'Motion and Heart Rate' set: heart_rate + motion text
    files. SLEEP-STAGE labels only (no AHI / no EHR). Watch tier."""

    def __init__(self, cfg, paths: Paths):
        self.paths = paths
        super().__init__(cfg, tier="watch", name="Michigan")

    def _key_for_index(self, i):
        return str(self.index[i][2])   # (hr_f, motion_f, sid)

    def _scan(self):
        root = self.paths.resolve("michigan")
        if root is None:
            LOG.warning("[Michigan] dir not found -> skipping"); return
        hr_files = list(root.glob("**/*heart*rate*.txt")) + list(root.glob("**/*_hr*.txt")) \
            + list(root.glob("**/hr/*.txt")) + list(root.glob("**/*heartrate*.csv"))
        seen = set()
        for hf in sorted(hr_files):
            sid = digits(hf.stem)
            if not sid or sid in seen:
                continue
            seen.add(sid)
            motion = self._find(root, sid, ["*motion*", "*accel*", "*acceleration*"])
            self.index.append((hf, motion, sid))

    @staticmethod
    def _find(root, sid, patterns):
        for p in patterns:
            for f in root.glob("**/" + p):
                if digits(f.stem) == sid:
                    return f
        return None

    @staticmethod
    def _read_txt(path):
        try:
            arr = np.genfromtxt(path, delimiter=None)
            if arr.ndim == 1:
                arr = arr[:, None]
            return arr
        except Exception:
            try:
                arr = np.genfromtxt(path, delimiter=",")
                return arr if arr.ndim > 1 else arr[:, None]
            except Exception:
                return None

    def __getitem__(self, i):
        hr_f, motion_f, sid = self.index[i]
        cfg = self.cfg
        def _build():
            sig = {}
            hr = self._read_txt(hr_f)
            if hr is not None and hr.shape[1] >= 2:
                t, v = hr[:, 0], hr[:, 1]
                v = v[t >= 0] if np.any(t >= 0) else v
                sig["cardiac"] = anti_alias_downsample(v, max(0.2, len(v) / cfg.window_seconds),
                                                       cfg.hub_specs["cardiac"]["fs"])[None, :]
            if motion_f is not None:
                mo = self._read_txt(motion_f)
                if mo is not None and mo.shape[1] >= 4:
                    t = mo[:, 0]; xyz = mo[:, 1:4]
                    keep = t >= 0 if np.any(t >= 0) else np.ones(len(t), bool)
                    xyz = xyz[keep]
                    fs_guess = max(1.0, len(xyz) / cfg.window_seconds)
                    sig["neuromuscular"] = np.stack(
                        [anti_alias_downsample(xyz[:, k], fs_guess,
                         cfg.hub_specs["neuromuscular"]["fs"]) for k in range(3)], 0)
            return sig
        try:
            return self._make_sample(self._signals_cached(sid, _build), sid, {})
        except Exception as e:
            LOG.warning("[Michigan] failed on %s (%s)", sid, e)
            return self._empty_item(sid)


# ============================================================================
# 6. LABEL STORES  (best-effort, self-reporting, >>> CONFIRM columns)
# ============================================================================

class MesaActigraphyDataset(_RealDataset):
    """MESA wrist actigraphy (watch tier): the 'activity' column -> neuromuscular
    hub, with AHI + age labels from the MESA PSG dataset CSV. This is the
    watch-to-PSG validation set (predict PSG-derived AHI from a wearable)."""

    def __init__(self, cfg, paths: Paths):
        self.paths = paths
        super().__init__(cfg, tier="watch", name="MESA-Act")

    def _scan(self):
        root = self.paths.resolve("mesa")
        if root is None:
            LOG.warning("[MESA-Act] mesa dir not found -> skipping"); return
        act_files = sorted((root / "Actigraphy").glob("*.csv")) if (root / "Actigraphy").exists() \
            else sorted(root.glob("**/Actigraphy/*.csv"))
        if not act_files:
            LOG.warning("[MESA-Act] no actigraphy csv found -> skipping"); return
        base = self.paths.base
        csv = find_dataset_csv(
            [Path(base) / "mesa" / "datasets", Path(base) / "mesa", root],
            ["*mesa-sleep-dataset*.csv", "*harmonized*.csv"],
            exclude=["Actigraphy", "actigraphy"])
        if csv:
            self.labels = build_tabular_store(csv, dataset="mesa")
            LOG.info("[MESA-Act] labels from %s", csv.name)
        for f in act_files:
            self.index.append((f, digits(f.stem)))
        self.cov = {"n_signal": len(self.index)}

    def __getitem__(self, i):
        f, sid = self.index[i]
        def _build():
            sig = {}
            if pd is not None:
                df = pd.read_csv(f, low_memory=False)
                ac = find_col(df.columns, ["activity", "counts", "axis1", "wholeminute"])
                if ac is not None:
                    a = pd.to_numeric(df[ac], errors="coerce").fillna(0).to_numpy()
                    seg = anti_alias_downsample(a, 1.0 / 30.0,
                                                self.cfg.hub_specs["neuromuscular"]["fs"])
                    sig["neuromuscular"] = seg[None, :]
            return sig
        try:
            return self._make_sample(self._signals_cached(sid, _build), sid,
                                     dict(lookup_label(self.labels, sid)))
        except Exception as e:
            LOG.warning("[MESA-Act] failed on %s (%s)", getattr(f, "name", f), e)
            return self._make_sample({}, sid, dict(lookup_label(self.labels, sid)))


def build_datasets(cfg: Config):
    paths = cfg.paths
    datasets = []
    if not cfg.smoke:
        for cls in [StanfordHSPDataset, SHHSDataset, MESADataset, MrOSDataset,
                    DreemDataset, MichiganDataset, MesaActigraphyDataset]:
            try:
                ds = cls(cfg, paths)
                if len(ds) > 0:
                    datasets.append(ds)
            except Exception as e:
                LOG.warning("[data] %s construction failed (%s)", cls.__name__, e)
    if not datasets:
        if not cfg.smoke:
            LOG.warning("No real windows found. Falling back to SYNTHETIC so the "
                        "pipeline still runs. Use --inspect to debug your paths.")
        n = cfg.max_per_dataset or 200
        datasets = [SyntheticSleepDataset(cfg, n, "psg", 1),
                    SyntheticSleepDataset(cfg, max(8, n // 2), "headband", 2),
                    SyntheticSleepDataset(cfg, max(8, n // 2), "watch", 3)]
    if not cfg.smoke:
        report_datasets(datasets)
    return ConcatDataset(datasets)


def split_dataset(ds, seed=0):
    """Subject-level split: all windows of a given recording/subject are kept in
    the same partition, so no subject appears in more than one split. This closes
    the window-level leakage that would otherwise let per-recording labels (AHI,
    age, survival) be memorized in training and scored on the same subject."""
    from collections import defaultdict
    children = ds.datasets if hasattr(ds, "datasets") else [ds]

    def subject_key(name, e):
        # index tuples: (f,pid,ann,start) | (f,pid,caisr,start) | (f,stem) | (hf,motion,sid)
        if isinstance(e, (tuple, list)):
            if len(e) == 3:                 # (hf, motion, sid) -> subject is sid
                return f"{name}:{e[2]}"
            if len(e) >= 2:                 # pid at position 1, or file stem
                return f"{name}:{e[1]}"
        return f"{name}:{e}"

    groups = defaultdict(list)
    gi = 0
    for ci, child in enumerate(children):
        name = getattr(child, "name", f"ds{ci}")
        index = getattr(child, "index", None)
        for i in range(len(child)):
            e = index[i] if (index is not None and i < len(index)) else i
            groups[subject_key(name, e)].append(gi)
            gi += 1

    subs = list(groups.keys())
    random.Random(seed).shuffle(subs)
    n_tr, n_va = max(1, int(0.7 * len(subs))), max(1, int(0.15 * len(subs)))
    tr_s, va_s, te_s = subs[:n_tr], subs[n_tr:n_tr + n_va], subs[n_tr + n_va:]

    def flat(ss):
        return [g for s in ss for g in groups[s]]
    tr, va, te = flat(tr_s), flat(va_s), flat(te_s)
    if not te:
        te = va
    LOG.info("subject-level split: %d subjects -> train=%d val=%d test=%d subjects "
             "(%d/%d/%d windows)", len(subs), len(tr_s), len(va_s), len(te_s),
             len(tr), len(va), len(te))
    return Subset(ds, tr), Subset(ds, va), Subset(ds, te)


