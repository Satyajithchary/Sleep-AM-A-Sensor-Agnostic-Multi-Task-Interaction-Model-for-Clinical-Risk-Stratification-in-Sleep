"""
On-disk caching layer.

Two independent caches are used to keep repeated runs fast on slow storage:
  1. A *window cache* -- each decoded (window-of-signal) is written once as a
     small `.npz` so a recording's raw EDF/H5/txt is never re-decoded.
  2. A *parsed-annotation cache* -- CAISR respiratory arrays and NSRR event
     interval lists are parsed from their source file once, ever.

Both are pure functions of `Config` plus a content signature, so they are
shared with `preprocess_cache` / `prewarm_parsed_cache`, which walk the
dataset list up front (recommended on spinning disks) instead of decoding
lazily inside the training loop.
"""
from __future__ import annotations

import hashlib
import time
from pathlib import Path
from typing import Optional

import numpy as np

from .config import LOG, Config
from .train import _fmt_hms, HUB_NAMES


def _cfg_cache_sig(cfg) -> str:
    s = f"w{cfg.window_seconds}_t{cfg.token_seconds}_" + "_".join(
        f"{h}{cfg.hub_specs[h]['fs']}x{cfg.hub_specs[h]['channels']}" for h in HUB_NAMES)
    return hashlib.md5(s.encode()).hexdigest()[:8]


def cache_window_path(cfg, name, key) -> Optional[Path]:
    import re
    if not getattr(cfg, "use_cache", False):
        return None
    root = cfg.cache_dir or str(Path(cfg.paths.base) / "PROCESSED" / "so1_cache")
    safe = re.sub(r"[^A-Za-z0-9_.-]", "_", str(key))
    shard = hashlib.md5(safe.encode()).hexdigest()[:2]
    return Path(root) / _cfg_cache_sig(cfg) / name / shard / (safe + ".npz")

def _parsed_cache_path(cfg, kind, src):
    """Small on-disk cache for PARSED annotation files (CAISR resp arrays, NSRR
    event intervals) so each annotation file is parsed once, ever."""
    if not getattr(cfg, "use_cache", False):
        return None
    root = cfg.cache_dir or str(Path(cfg.paths.base) / "PROCESSED" / "so1_cache")
    h = hashlib.md5(str(src).encode()).hexdigest()
    return Path(root) / _cfg_cache_sig(cfg) / "_parsed" / kind / (h + ".npz")


def cache_selfcheck(datasets, cfg, n_per=6):
    """Sample a few windows per dataset and report cache hit-rate, raw npz read
    time, and full ds[i] time. Distinguishes 'disk is slow' from 'cache load is
    failing and silently decoding'."""
    if not getattr(cfg, "use_cache", False):
        LOG.warning("cache self-check: caching is DISABLED (--no_cache).")
        return
    import random
    hits = tot = fails = 0
    load_t = cold_t = warm_t = 0.0
    for ds in datasets:
        if len(ds) == 0:
            continue
        for i in random.sample(range(len(ds)), min(n_per, len(ds))):
            tot += 1
            cf = cache_window_path(ds.cfg, ds.name, ds._key_for_index(i))
            if cf is not None and cf.exists():
                hits += 1
                t = time.time()
                try:
                    with np.load(cf) as z:
                        _ = [z[k] for k in z.files]
                except Exception:
                    fails += 1
                load_t += time.time() - t
            t = time.time(); _ = ds[i]; cold_t += time.time() - t     # 1st: may parse annotation
            t = time.time(); _ = ds[i]; warm_t += time.time() - t     # 2nd: annotation cached
    avg_load = 1000 * load_t / max(hits, 1)
    avg_cold = 1000 * cold_t / max(tot, 1)
    avg_warm = 1000 * warm_t / max(tot, 1)
    pct = 100.0 * hits / max(tot, 1)
    LOG.info("cache self-check: %d/%d cached (%.0f%%) | npz %.0f ms | window cold %.0f ms / "
             "warm %.0f ms | %.1f win/s", hits, tot, pct, avg_load, avg_cold, avg_warm,
             1000.0 / max(avg_warm, 1e-6))
    if fails:
        LOG.warning("cache self-check: %d cached files FAILED to load and were decoded. "
                    "Delete them and re-run --preprocess.", fails)
    if pct < 99:
        LOG.warning("cache self-check: %d/%d windows NOT cached -> decoded live. Re-run "
                    "--preprocess.", tot - hits, tot)
    if avg_cold - avg_warm > 100:
        LOG.warning("cache self-check: annotation parsing costs ~%.0f ms/window on first "
                    "touch (cold %.0f vs warm %.0f). This dominates epoch 1. Enable the "
                    "parsed-annotation cache (default on) so each file is parsed once.",
                    avg_cold - avg_warm, avg_cold, avg_warm)
    elif avg_warm > 100:
        LOG.warning("cache self-check: even warm reads are slow (%.0f ms). Bottleneck is npz "
                    "decode/make_sample, not annotations.", avg_warm)


def preprocess_cache(datasets, cfg, device=None):
    """Populate the window cache in a single process, in file order, so each
    recording is decoded exactly ONCE (the full-file LRU) and only one file is
    held in RAM at a time. Already-cached windows are skipped, so a crashed run
    resumes from where it stopped. No DataLoader / no workers = low memory."""
    LOG.info("=" * 70)
    LOG.info("PREPROCESS: decoding every window once into the cache (resumable).")
    LOG.info("  cache dir: %s", cfg.cache_dir or str(Path(cfg.paths.base) / "PROCESSED" / "so1_cache"))
    LOG.info("  mode: single-process, file-grouped (RAM-safe). num_workers ignored here.")
    grand_done = grand_todo = 0
    for ds in datasets:
        nb = len(ds)
        if nb == 0:
            continue
        # index is already grouped by file, so range order keeps file locality
        missing = [i for i in range(nb) if not ds._cache_hit(i)]
        cached = nb - len(missing)
        grand_done += cached; grand_todo += len(missing)
        LOG.info("[preprocess:%s] %d/%d already cached, %d to decode",
                 ds.name, cached, nb, len(missing))
        if not missing:
            LOG.info("[preprocess:%s] fully cached -> skipping", ds.name)
            continue
        t0 = time.time(); step = max(50, cfg.log_every * 10)
        for n, i in enumerate(missing, 1):
            try:
                _ = ds[i]                       # decodes + writes the .npz (atomic)
            except Exception as e:
                LOG.warning("[preprocess:%s] window %d failed (%s)", ds.name, i, e)
            if n % step == 0 or n == len(missing):
                el = time.time() - t0; ips = n / max(el, 1e-9)
                eta = (len(missing) - n) / max(ips, 1e-9)
                LOG.info("[preprocess:%s] %d/%d decoded  %.1f win/s  ETA %dm%02ds",
                         ds.name, n, len(missing), ips, int(eta) // 60, int(eta) % 60)
        LOG.info("[preprocess:%s] done in %.0fs", ds.name, time.time() - t0)
    prewarm_parsed_cache(datasets, cfg)
    LOG.info("PREPROCESS complete (%d were already cached, %d newly decoded). "
             "Training now reads the cache.", grand_done, grand_todo)
    LOG.info("=" * 70)


def prewarm_parsed_cache(datasets, cfg):
    """Parse every annotation file (CAISR csv / NSRR xml) exactly once, writing
    the small parsed .npz cache, so epoch 1 never pays the ~0.7 s/file parse."""
    if not getattr(cfg, "use_cache", False):
        return
    from concurrent.futures import ThreadPoolExecutor
    LOG.info("-" * 70)
    LOG.info("PREWARM: building parsed-annotation cache (one-time, so training is warm)")
    for ds in datasets:
        # collect unique annotation files from this dataset's index (position 2)
        seen, anns = set(), []
        for rec in getattr(ds, "index", []):
            ann = rec[2] if len(rec) > 2 else None
            if ann is None or str(ann) in seen:
                continue
            seen.add(str(ann)); anns.append(ann)
        fn = ds._caisr if hasattr(ds, "_caisr") else (ds._nsrr if hasattr(ds, "_nsrr") else None)
        if not anns or fn is None:
            continue
        LOG.info("[prewarm:%s] parsing %d annotation files...", ds.name, len(anns))
        t0 = time.time(); done = 0
        with ThreadPoolExecutor(max_workers=max(cfg.num_workers, 4)) as ex:
            for _ in ex.map(lambda a: fn(a), anns):
                done += 1
                if done % 500 == 0:
                    LOG.info("[prewarm:%s] %d/%d (%.0f files/s)", ds.name, done, len(anns),
                             done / max(time.time() - t0, 1e-9))
        LOG.info("[prewarm:%s] done %d files in %s", ds.name, len(anns),
                 _fmt_hms(time.time() - t0))
    LOG.info("PREWARM complete. Annotation parsing is now cached on disk.")


