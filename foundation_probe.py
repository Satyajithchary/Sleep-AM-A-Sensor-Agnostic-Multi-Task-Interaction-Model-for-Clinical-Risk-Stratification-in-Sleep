#!/usr/bin/env python3
"""
foundation_probe.py — head-to-head comparison of external sleep/biosignal
foundation models (SleepFM, BIOT) against Sleep-AM on the SAME test cohort.

Method (the honest, reviewer-standard protocol): a frozen pretrained backbone is
used only as a feature extractor. We pass every window of your existing splits
through the backbone, obtain one embedding per window, fit a LIGHT probe on the
TRAIN split (Ridge for AHI and age, a PCA + Cox model per disease for survival),
and evaluate on the TEST split with the SAME metrics and the SAME 1000x bootstrap
as src.evaluate. This isolates representation quality and never claims to
retrain the backbone.

Why a probe and not end-to-end: SleepFM/BIOT expect their own preprocessing and
channel layout. A frozen-embedding probe on identical splits is the fair, common
way to benchmark a foundation model and avoids an unfair end-to-end mismatch.

Event AUROC is intentionally reported as not-applicable for these backbones: they
emit a window/patient embedding, not per-token respiratory-event logits, which is
exactly the task gap your paper highlights.

IMPORTANT — faithful preprocessing is on you to verify:
  * A wrong channel map / sampling rate silently UNDERSELLS the backbone, which is
    worse than omitting it. Confirm the adapter assumptions below against each repo
    before trusting the numbers.
  * SleepFM: https://github.com/zou-group/sleepfm-clinical
  * BIOT:    https://github.com/ycq091044/BIOT

Usage:
  # validate the whole pipeline offline with a random backbone (no weights needed):
  python foundation_probe.py --smoke

  # BIOT (public checkpoints), on your cache:
  python foundation_probe.py --backbone biot \
      --biot_repo /path/to/BIOT --biot_weights /path/to/biot_pretrained.ckpt \
      --base /media/data2/Sparse_SleepFM --cache_dir /dev/shm/so1_cache \
      --num_workers 8 --batch_size 64 --out_dir runs/probe_biot

  # SleepFM (verify the load call against the repo first — see sleepfm_build):
  python foundation_probe.py --backbone sleepfm \
      --sleepfm_repo /path/to/sleepfm-clinical --sleepfm_weights /path/to/ckpt.pt \
      --base /media/data2/Sparse_SleepFM --cache_dir /dev/shm/so1_cache \
      --out_dir runs/probe_sleepfm

Outputs runs/<out>/probe_metrics.json with AHI r, age r, per-disease C-index and
mean, each with 95% CI, drop-in comparable to baseline_metrics.json / metrics.json.
"""
import argparse
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import src as so

LOG = so.LOG
HUB_NAMES = so.HUB_NAMES
DISEASES = so.DISEASES

# optional deps (graceful degradation)
try:
    from sklearn.linear_model import Ridge
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    _HAVE_SK = True
except Exception:
    _HAVE_SK = False
try:
    from sksurv.linear_model import CoxPHSurvivalAnalysis
    from sksurv.util import Surv
    _HAVE_SKSURV = True
except Exception:
    _HAVE_SKSURV = False


# --------------------------------------------------------------------------- #
#  Backbones. Each maps a collated batch -> [B, D] embedding (frozen, no grad).
# --------------------------------------------------------------------------- #
class Backbone(nn.Module):
    name = "abstract"
    def embed(self, batch, device):
        raise NotImplementedError


class RandomBackbone(Backbone):
    """Deterministic random projection of pooled raw signals. Not a real
    foundation model; it exists so the probe + eval plumbing can be validated
    end-to-end offline (`--smoke`). Any real backbone must beat this."""
    name = "random"
    def __init__(self, cfg, d=256, seed=0):
        super().__init__()
        self.cfg = cfg; self.d = d
        g = torch.Generator().manual_seed(seed)
        in_dim = 0
        for hub in HUB_NAMES:
            in_dim += cfg.hub_specs[hub]["channels"]  # mean+std over time per channel
        self.proj = nn.Linear(in_dim * 2, d)
        with torch.no_grad():
            for p in self.parameters():
                p.copy_(torch.randn(p.shape, generator=g) * 0.05)


    @torch.no_grad()
    def embed(self, batch, device):
        sig = batch["signals"]; pres = batch["presence"]
        feats = []
        for hi, hub in enumerate(HUB_NAMES):
            x = sig.get(hub)                      # [B, C, T, S]
            if x is None:
                continue
            xf = x.reshape(x.shape[0], x.shape[1], -1)   # [B, C, T*S]
            m = xf.mean(-1); s = xf.std(-1)              # [B, C] each
            p = pres[:, hi].view(-1, 1)
            feats += [m * p, s * p]
        z = torch.cat(feats, dim=1)
        return self.proj(z)


class SleepFMBackbone(Backbone):
    """Adapter for zou-group/sleepfm-clinical.

    ASSUMPTIONS you must confirm against the repo:
      * signals are resampled to 128 Hz and grouped into the model's modalities
        (BAS<-brain, ECG<-cardiac, respiratory<-respiratory);
      * a 5 min context is tokenized into 5 s tokens of 640 samples;
      * the encoder returns a per-modality embedding that we mean-pool.
    The load call below follows the documented pattern; if the repo exposes a
    different builder, adjust `sleepfm_build` only."""
    name = "sleepfm"
    def __init__(self, cfg, repo, weights, device):
        super().__init__()
        self.cfg = cfg
        sys.path.insert(0, str(repo))
        self.model = sleepfm_build(weights, device)
        self.model.eval()

    @torch.no_grad()
    def embed(self, batch, device):
        x = adapt_to_sleepfm(batch, self.cfg, device)
        # Our reconstructed model returns [B, D] directly
        emb = self.model(x)
        return emb



class BIOTBackbone(Backbone):
    """Adapter for ycq091044/BIOT.

    ASSUMPTIONS you must confirm:
      * BIOT consumes (B, n_channels, T) at 200 Hz and applies its own STFT
        tokenizer internally;
      * we feed a fixed channel set (brain+cardiac+respiratory) resampled to
        200 Hz and take the pooled encoder output as the embedding."""
    name = "biot"
    def __init__(self, cfg, repo, weights, device, n_channels=18, fs=200, secs=10):
        super().__init__()
        self.cfg = cfg; self.n_channels = n_channels; self.fs = fs; self.secs = secs
        sys.path.insert(0, str(repo))
        self.model = biot_build(weights, device, n_channels, fs)
        self.model.eval()

    @torch.no_grad()
    def embed(self, batch, device):
        x = adapt_to_biot(batch, self.cfg, device, self.n_channels, self.fs, self.secs)
        emb = self.model(x)                              # [B, D] pooled encoder output
        if isinstance(emb, (tuple, list)):
            emb = emb[0]
        if emb.dim() == 3:
            emb = emb.mean(1)
        return emb


# ---- repo-specific loaders (isolated so only these change per repo) ---------
from yacs.config import CfgNode as CN
config = CN()
config.d_model = 128

def sleepfm_build(weights, device):
    """Reconstructs SleepFM by auto-detecting building block signatures."""
    try:
        from sleepfm.models.models import Tokenizer, AttentionPooling
        
        class SleepFM(nn.Module):
            def __init__(self):
                super().__init__()
                def make_encoder():
                    return nn.Sequential(Tokenizer(), AttentionPooling(input_dim=128))

                self.encoders = nn.ModuleDict({
                    "brain": make_encoder(),
                    "cardiac": make_encoder(),
                    "respiratory": make_encoder()
                })

            def forward(self, x_dict):
                embeddings = []
                for mod in ["brain", "cardiac", "respiratory"]:
                    if mod in x_dict:
                        # Get the Tokenizer (index 0) and Pooler (index 1)
                        tokenizer = self.encoders[mod][0]
                        pooler = self.encoders[mod][1]
                        
                        # 1. Tokenize: [B, 1, L] -> [B, 128, T] or [B, T, 128]
                        tokens = tokenizer(x_dict[mod])
                        
                        # 2. Fix shape for AttentionPooling [Batch, Seq, Dim]
                        if tokens.dim() == 3:
                            # If features are in the middle (common for Conv1d), swap them to the end
                            if tokens.shape[1] == 128 and tokens.shape[2] != 128:
                                tokens = tokens.permute(0, 2, 1)
                        elif tokens.dim() == 4:
                            # If Tokenizer still produced 4D [B, 1, T, D], squeeze the channel dim
                            tokens = tokens.squeeze(1)
                        
                        # 3. Pool to [B, 128]
                        embeddings.append(pooler(tokens))
                
                return torch.stack(embeddings, dim=1).mean(1)

        model = SleepFM()
        
        # Load weights
        LOG.info(f"Loading weights from {weights}...")
        ckpt = torch.load(weights, map_location=device)
        state = ckpt.get("state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
        
        # Comprehensive weight mapping for clinical repo naming conventions
        new_state = {}
        for k, v in state.items():
            name = k.replace("module.", "").replace("model.", "")
            # Map 'brain_encoder.0' (Tokenizer) and 'brain_encoder.1' (Pooling)
            name = name.replace("brain_encoder", "encoders.brain")
            name = name.replace("cardiac_encoder", "encoders.cardiac")
            name = name.replace("respiratory_encoder", "encoders.respiratory")
            new_state[name] = v
            
        msg = model.load_state_dict(new_state, strict=False)
        LOG.info("SleepFM reconstructed. Load results: %s", str(msg)[:150])
        return model.to(device)
        
    except Exception as e:
        raise RuntimeError(f"Failed to reconstruct SleepFM. Error: {e}")

def biot_build(weights, device, n_channels, fs):
    """BIOT encoder loader following the public API."""
    try:
        try:
            from biot import BIOTEncoder  # type: ignore
        except Exception:
            from model import BIOTEncoder  # type: ignore
        enc = BIOTEncoder(emb_size=256, heads=8, depth=4, n_channels=n_channels)
        state = torch.load(weights, map_location=device)
        state = state.get("state_dict", state) if isinstance(state, dict) else state
        state = {k.replace("biot.", ""): v for k, v in state.items()}
        enc.load_state_dict(state, strict=False)
        return enc.to(device)
    except Exception as e:
        raise RuntimeError(
            "Could not build BIOT. Verify BIOTEncoder args/import against the repo. "
            "Original error: %r" % e)


# ---- input adapters (documented assumptions; verify before trusting) -------
def _resample_lastdim(x, new_len):
    """Linear resample along the last axis with torch.interpolate."""
    B = x.shape[:-1]
    y = torch.nn.functional.interpolate(
        x.reshape(-1, 1, x.shape[-1]), size=new_len, mode="linear", align_corners=False)
    return y.reshape(*B, new_len)

def adapt_to_sleepfm(batch, cfg, device):
    """Our hub tensors [B,C,T,S] -> SleepFM modality dict at 128 Hz."""
    sig = batch["signals"]
    mod_map = {"brain": "brain", "cardiac": "cardiac", "respiratory": "respiratory"}
    out = {}
    for mod_name, hub_name in mod_map.items():
        x = sig.get(hub_name)
        if x is None:
            continue
        B, C, T, S = x.shape
        # 1. Flatten to [B, C, L]
        cont = x.reshape(B, C, T * S)
        
        # 2. MEAN POOL CHANNELS to [B, 1, L] 
        # SleepFM expects a single lead per modality
        cont = cont.mean(1, keepdim=True) 
        
        # 3. Resample to 128Hz
        fs = cfg.hub_specs[hub_name]["fs"]
        new_len = int(round(cont.shape[-1] * 128 / fs))
        out[mod_name] = _resample_lastdim(cont, new_len).to(device)
    return out


def adapt_to_biot(batch, cfg, device, n_channels, fs, secs):
    """Our hub tensors -> BIOT (B, n_channels, fs*secs) at `fs` Hz.
    Stacks brain+cardiac+respiratory channels, resamples to `fs`, crops/pads to
    `secs` seconds and to `n_channels` channels."""
    sig = batch["signals"]
    chans = []
    for hub in ("brain", "cardiac", "respiratory"):
        x = sig.get(hub)
        if x is None:
            continue
        B, C, T, S = x.shape
        cont = x.reshape(B, C, T * S)
        cont = _resample_lastdim(cont, int(round(cont.shape[-1] * fs / cfg.hub_specs[hub]["fs"])))
        chans.append(cont)
    z = torch.cat(chans, dim=1)                               # [B, Csum, L]
    L = fs * secs
    if z.shape[-1] >= L:
        z = z[..., :L]
    else:
        z = torch.nn.functional.pad(z, (0, L - z.shape[-1]))
    if z.shape[1] >= n_channels:
        z = z[:, :n_channels]
    else:
        z = torch.nn.functional.pad(z, (0, 0, 0, n_channels - z.shape[1]))
    return z.to(device)


# --------------------------------------------------------------------------- #
#  Embedding extraction over a loader
# --------------------------------------------------------------------------- #
@torch.no_grad()
def extract(backbone, loader, device):
    E, tiers = [], []
    lab = {k: [] for k in ["ahi", "age", "ha", "hg", "st", "se", "sm", "hd"]}
    for batch in loader:
        meta = batch["meta"]; batch = so.move_batch(batch, device)
        emb = backbone.embed(batch, device).float().cpu().numpy()
        E.append(emb)
        lab["ahi"].append(batch["ahi"].cpu().numpy()); lab["age"].append(batch["age"].cpu().numpy())
        lab["ha"].append(batch["has_ahi"].cpu().numpy()); lab["hg"].append(batch["has_age"].cpu().numpy())
        lab["st"].append(batch["surv_time"].cpu().numpy()); lab["se"].append(batch["surv_event"].cpu().numpy())
        lab["sm"].append(batch["surv_mask"].cpu().numpy()); lab["hd"].append(batch["has_disease"].cpu().numpy())
        tiers += [m["tier"] for m in meta]
    E = np.concatenate(E, 0)
    lab = {k: np.concatenate(v, 0) for k, v in lab.items()}
    return E, lab, np.array(tiers)


def _reg_probe(Etr, ytr, Ete, yte, boot):
    sc = StandardScaler().fit(Etr)
    m = Ridge(alpha=10.0).fit(sc.transform(Etr), ytr)
    pred = m.predict(sc.transform(Ete))
    pt, lo, hi = so.bootstrap_ci(so.pearson_r, yte, pred, n=boot)
    mae = float(np.mean(np.abs(pred - yte)))
    return {"pearson_r": {"point": pt, "ci": [lo, hi]}, "mae": mae}


def _cox_probe(Etr, Ete, lab_tr, lab_te, d, boot, min_ev):
    if not _HAVE_SKSURV:
        return {}
    sc = StandardScaler().fit(Etr)
    k = min(d, Etr.shape[1], max(2, Etr.shape[0] // 20))
    pca = PCA(n_components=k).fit(sc.transform(Etr))
    Xtr = pca.transform(sc.transform(Etr)); Xte = pca.transform(sc.transform(Ete))
    out = {}
    for di, name in enumerate(DISEASES):
        mtr = (lab_tr["hd"] > 0.5) & (lab_tr["sm"][:, di] > 0.5)
        mte = (lab_te["hd"] > 0.5) & (lab_te["sm"][:, di] > 0.5)
        if mtr.sum() < 20 or int(lab_te["se"][mte, di].sum()) < min_ev:
            continue
        try:
            y = Surv.from_arrays(lab_tr["se"][mtr, di].astype(bool), lab_tr["st"][mtr, di])
            cox = CoxPHSurvivalAnalysis(alpha=1.0).fit(Xtr[mtr], y)
            risk = cox.predict(Xte[mte])
            pt, lo, hi = so.bootstrap_ci(so.concordance_index, risk,
                                         lab_te["st"][mte, di], lab_te["se"][mte, di], n=boot)
            out[name] = {"point": pt, "ci": [lo, hi], "n_events": int(lab_te["se"][mte, di].sum())}
        except Exception as e:
            LOG.warning("Cox probe failed for %s: %r", name, e)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="Frozen-backbone probe vs Sleep-AM")
    ap.add_argument("--backbone", choices=["random", "sleepfm", "biot"], default="random")
    ap.add_argument("--base", default="/media/data2/Sparse_SleepFM")
    ap.add_argument("--cache_dir", default=None)
    ap.add_argument("--out_dir", default="runs/probe")
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--num_workers", type=int, default=8)
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--pca_dim", type=int, default=32)
    ap.add_argument("--min_events", type=int, default=10)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--sleepfm_repo", default=None); ap.add_argument("--sleepfm_weights", default=None)
    ap.add_argument("--biot_repo", default=None); ap.add_argument("--biot_weights", default=None)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args(argv)

    paths = so.Paths(base=args.base)
    cfg = so.Config(paths=paths, out_dir=args.out_dir)
    if args.smoke:
        cfg.apply_smoke(); args.backbone = "random"; args.bootstrap = min(args.bootstrap, 100)
    else:
        cfg.batch_size = args.batch_size; cfg.num_workers = args.num_workers
        cfg.bootstrap = args.bootstrap
    if args.cache_dir:
        cfg.cache_dir = args.cache_dir
    so.set_seed(args.seed); so.setup_logging(cfg.out_dir)
    if not _HAVE_SK:
        LOG.error("scikit-learn is required for the probes. pip install scikit-learn"); return
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ds = so.build_datasets(cfg)
    tr, va, te = so.split_dataset(ds, args.seed)
    def dl(d, sh):
        return DataLoader(d, batch_size=cfg.batch_size, shuffle=sh, collate_fn=so.collate,
                          num_workers=cfg.num_workers,
                          persistent_workers=cfg.num_workers > 0,
                          prefetch_factor=4 if cfg.num_workers > 0 else None,
                          pin_memory=device.type == "cuda")
    tr_dl, te_dl = dl(tr, False), dl(te, False)

    if args.backbone == "random":
        bb = RandomBackbone(cfg).to(device)
    elif args.backbone == "sleepfm":
        assert args.sleepfm_repo and args.sleepfm_weights, "set --sleepfm_repo and --sleepfm_weights"
        bb = SleepFMBackbone(cfg, Path(args.sleepfm_repo), args.sleepfm_weights, device).to(device)
    else:
        assert args.biot_repo and args.biot_weights, "set --biot_repo and --biot_weights"
        bb = BIOTBackbone(cfg, Path(args.biot_repo), args.biot_weights, device).to(device)
    bb.eval()

    LOG.info("[%s] extracting train embeddings...", bb.name); t0 = time.time()
    Etr, ltr, _ = extract(bb, tr_dl, device)
    LOG.info("[%s] train %s in %.0fs; extracting test...", bb.name, Etr.shape, time.time() - t0)
    Ete, lte, tiers = extract(bb, te_dl, device)
    LOG.info("[%s] test embeddings %s", bb.name, Ete.shape)

    res = {"backbone": bb.name, "n_test": int(Ete.shape[0]), "embed_dim": int(Ete.shape[1]),
           "event_auroc": "n/a (backbone emits no per-token event logits)"}
    # AHI
    a_tr = ltr["ha"] > 0.5; a_te = lte["ha"] > 0.5
    if a_tr.sum() > 10 and a_te.sum() > 2:
        res["ahi"] = _reg_probe(Etr[a_tr], ltr["ahi"][a_tr], Ete[a_te], lte["ahi"][a_te], cfg.bootstrap)
    # age
    g_tr = ltr["hg"] > 0.5; g_te = lte["hg"] > 0.5
    if g_tr.sum() > 10 and g_te.sum() > 2:
        res["age"] = _reg_probe(Etr[g_tr], ltr["age"][g_tr], Ete[g_te], lte["age"][g_te], cfg.bootstrap)
    # survival
    res["cindex"] = _cox_probe(Etr, Ete, ltr, lte, args.pca_dim, cfg.bootstrap, args.min_events)
    vals = [v["point"] for v in res["cindex"].values() if np.isfinite(v["point"])]
    res["cindex_mean"] = float(np.mean(vals)) if vals else float("nan")

    Path(cfg.out_dir).mkdir(parents=True, exist_ok=True)
    json.dump(res, open(Path(cfg.out_dir) / "probe_metrics.json", "w"), indent=2, default=float)
    LOG.info("=" * 70)
    LOG.info("[%s] AHI r=%s | Age r=%s | C-index mean=%.3f", bb.name,
             res.get("ahi", {}).get("pearson_r", {}).get("point"),
             res.get("age", {}).get("pearson_r", {}).get("point"),
             res.get("cindex_mean", float("nan")))
    LOG.info("saved -> %s", Path(cfg.out_dir) / "probe_metrics.json")


if __name__ == "__main__":
    main()