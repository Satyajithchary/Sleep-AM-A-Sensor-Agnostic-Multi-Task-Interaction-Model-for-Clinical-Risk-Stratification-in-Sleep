"""
Checkpoint save/load/prune helpers shared by pretraining, fine-tuning, and
resume logic in `main.py` (model + optimizer + RNG state + a small "extra"
metadata dict, e.g. epoch/best-loss/validation metrics).
"""
from __future__ import annotations

import os
import re
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from .config import LOG

def save_ckpt(model, opt, cfg, path, extra=None):
    """Atomic checkpoint write with full training state (model, optimizer, RNG,
    epoch/stage/best in `extra`) so a run can resume exactly."""
    cfg_d = asdict(cfg); cfg_d["paths"] = asdict(cfg.paths)
    blob = {"model": model.state_dict(),
            "opt": opt.state_dict() if opt else None,
            "cfg": cfg_d, "extra": extra or {},
            "rng_torch": torch.get_rng_state(),
            "rng_numpy": np.random.get_state(),
            "torch_version": torch.__version__}
    try:
        import random as _r
        blob["rng_python"] = _r.getstate()
    except Exception:
        pass
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / (path.name + ".tmp")
    torch.save(blob, tmp); os.replace(tmp, path)
    ep = (extra or {}).get("epoch")
    LOG.info("saved checkpoint -> %s%s", path, f" (epoch {ep})" if ep is not None else "")


def load_ckpt(model, path, device, opt=None, strict=True, restore_rng=True):
    ck = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(ck["model"], strict=strict)
    if opt is not None and ck.get("opt") is not None:
        try:
            opt.load_state_dict(ck["opt"])
        except Exception as e:
            LOG.warning("optimizer state not restored (%s)", e)
    if restore_rng:
        try:
            rt = ck.get("rng_torch")
            if rt is not None:
                torch.set_rng_state(rt.cpu() if hasattr(rt, "cpu") else rt)
            if ck.get("rng_numpy") is not None:
                np.random.set_state(ck["rng_numpy"])
            if ck.get("rng_python") is not None:
                import random as _r; _r.setstate(ck["rng_python"])
        except Exception:
            pass
    LOG.info("loaded checkpoint <- %s", path)
    return ck


def prune_snapshots(out_dir, prefix, keep):
    if not keep or keep <= 0:
        return
    def _epnum(p):
        m = re.findall(r"\d+", p.stem)
        return int(m[-1]) if m else 0
    snaps = sorted(Path(out_dir).glob(prefix + "*.pt"), key=_epnum)
    for p in snaps[:-keep]:
        try:
            p.unlink()
        except Exception:
            pass


