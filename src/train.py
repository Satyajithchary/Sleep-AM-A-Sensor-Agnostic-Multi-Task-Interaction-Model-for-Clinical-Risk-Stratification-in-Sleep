"""
Training loops and test-time evaluation.

`train_pretrain` runs one epoch of masked-signal-modeling (Stage 1).
`train_finetune` runs one epoch of the joint multi-task objective (Stage 2),
with modality dropout applied per Section III-E of the paper. `evaluate` runs
a full pass with 1000x-bootstrap confidence intervals and reduced-channel
("device tier") breakdowns, matching the paper's Tables II-IV and VII-VIII.
"""
from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn as nn

from .config import LOG, HUB_NAMES, N_HUBS, DISEASES, N_DISEASES
from .models import build_msm_mask, msm_loss, multitask_loss
from .metrics import pearson_r, roc_auc, concordance_index, bootstrap_ci

def move_batch(batch, device):
    batch["signals"] = {k: v.to(device) for k, v in batch["signals"].items()}
    for k in list(batch.keys()):
        if k not in ("signals", "meta"):
            batch[k] = batch[k].to(device)
    return batch


def apply_modality_dropout(batch, p, device):
    if p <= 0:
        return batch
    pres = batch["presence"]; B = pres.size(0)
    drop = (torch.rand(B, N_HUBS, device=device) < p) & (pres > 0.5)
    keep = (pres > 0.5) & (~drop)
    for b in torch.where(keep.sum(1) == 0)[0]:
        present = torch.where(pres[b] > 0.5)[0]
        if len(present):
            drop[b, present[0]] = False
    batch["presence"] = pres * (~drop).float()
    return batch


def _progress(tag, ep, i, nb, t0, extra=""):
    el = time.time() - t0
    ips = (i + 1) / max(el, 1e-9)
    eta = (nb - (i + 1)) / max(ips, 1e-9)
    LOG.info("[%s] ep%d  batch %d/%d  %.1f it/s  ETA %dm%02ds  %s",
             tag, ep, i + 1, nb, ips, int(eta) // 60, int(eta) % 60, extra)


def banner(title, *lines):
    LOG.info("=" * 70)
    LOG.info("  %s", title)
    for ln in lines:
        LOG.info("  %s", ln)
    LOG.info("=" * 70)


def _fmt_hms(sec):
    sec = int(max(sec, 0)); h, r = divmod(sec, 3600); m, s = divmod(r, 60)
    return f"{h}h{m:02d}m" if h else f"{m}m{s:02d}s"


def _log_now(i, nb, log_every):
    return (i + 1) in (1, 2, 5, 10, 20, 50) or (i + 1) % log_every == 0 or i + 1 == nb


def train_pretrain(model, loader, cfg, device, opt, ep=1):
    model.train(); n = tot = 0.0; t0 = time.time(); nb = len(loader)
    for i, batch in enumerate(loader):
        if i == 0:
            LOG.info("[pretrain] first batch ready in %.1fs (worker warmup + data read); "
                     "training now...", time.time() - t0)
        batch = move_batch(batch, device)
        mask = build_msm_mask(batch["presence"], cfg, device)
        loss = msm_loss(model(batch, "pretrain", mask=mask), mask)
        opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip); opt.step()
        bs = batch["presence"].size(0); tot += float(loss) * bs; n += bs
        if _log_now(i, nb, cfg.log_every):
            _progress("pretrain", ep, i, nb, t0, f"msm={tot / max(n, 1):.4f}")
    return tot / max(n, 1)


def train_finetune(model, loader, cfg, device, opt, ep=1):
    model.train(); n = tot = 0.0; agg = {}; t0 = time.time(); nb = len(loader)
    for i, batch in enumerate(loader):
        if i == 0:
            LOG.info("[finetune] first batch ready in %.1fs; training now...", time.time() - t0)
        batch = move_batch(batch, device)
        batch = apply_modality_dropout(batch, cfg.modality_dropout, device)
        loss, logs = multitask_loss(model(batch, "finetune"), batch, cfg)
        opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip); opt.step()
        bs = batch["presence"].size(0); tot += float(loss) * bs; n += bs
        for k, v in logs.items():
            agg[k] = agg.get(k, 0.0) + v * bs
        if _log_now(i, nb, cfg.log_every):
            heads = " ".join(f"{k}={agg[k] / max(n, 1):.3f}"
                             for k in ("ahi", "age", "event", "disease") if k in agg)
            _progress("finetune", ep, i, nb, t0, f"loss={tot / max(n, 1):.3f} {heads}")
    return tot / max(n, 1), {k: v / max(n, 1) for k, v in agg.items()}


@torch.no_grad()
def evaluate(model, loader, cfg, device, tag="test", boot=None, keep_hubs=None):
    boot = cfg.bootstrap if boot is None else boot
    model.eval()
    A = {k: [] for k in ["pa", "pg", "pr", "ga", "gg", "st", "se", "sm", "ha", "hg", "hd",
                          "pe", "ye", "he"]}
    tiers = []
    T = cfg.tokens_per_window
    for batch in loader:
        meta = batch["meta"]; batch = move_batch(batch, device)
        if keep_hubs is not None:                 # simulate a reduced device tier
            for hi, hub in enumerate(HUB_NAMES):
                if hub not in keep_hubs:
                    batch["presence"][:, hi] = 0.0
                    if hub in batch["signals"]:
                        batch["signals"][hub] = torch.zeros_like(batch["signals"][hub])
        out = model(batch, "finetune")
        A["pa"].append(out["ahi"].cpu().numpy()); A["pg"].append(out["age"].cpu().numpy())
        A["pr"].append(out["risk"].cpu().numpy())
        A["ga"].append(batch["ahi"].cpu().numpy()); A["gg"].append(batch["age"].cpu().numpy())
        A["st"].append(batch["surv_time"].cpu().numpy()); A["se"].append(batch["surv_event"].cpu().numpy())
        A["sm"].append(batch["surv_mask"].cpu().numpy())
        A["ha"].append(batch["has_ahi"].cpu().numpy()); A["hg"].append(batch["has_age"].cpu().numpy())
        A["hd"].append(batch["has_disease"].cpu().numpy())
        if "event_logits" in out:                     # P(any respiratory event) per token
            prob = torch.softmax(out["event_logits"], dim=-1)
            pe = (1.0 - prob[..., 0]).cpu().numpy()    # class 0 = "no event"
            A["pe"].append(pe)
            A["ye"].append((batch["events"] > 0).float().cpu().numpy())
            A["he"].append(batch["has_events"].cpu().numpy())
        tiers += [m["tier"] for m in meta]

    cat = lambda L, w=1: (np.concatenate(L) if L else np.zeros((0,) if w == 1 else (0, N_DISEASES)))
    pa, pg, ga, gg = cat(A["pa"]), cat(A["pg"]), cat(A["ga"]), cat(A["gg"])
    ha, hg, hd = cat(A["ha"]), cat(A["hg"]), cat(A["hd"])
    pr = cat(A["pr"], 2); st = cat(A["st"], 2); se = cat(A["se"], 2); sm = cat(A["sm"], 2)
    pe = np.concatenate(A["pe"]) if A["pe"] else np.zeros((0, T))
    ye = np.concatenate(A["ye"]) if A["ye"] else np.zeros((0, T))
    he = np.concatenate(A["he"]) if A["he"] else np.zeros((0,))
    tiers = np.array(tiers)

    def metrics_for(sel):
        r = {"n": int(sel.sum())}
        m = sel & (ha > 0.5)
        if m.sum() > 1:
            pt, lo, hi = bootstrap_ci(pearson_r, pa[m], ga[m], n=boot)
            r["ahi_pearson_r"] = {"point": pt, "ci": [lo, hi]}
            r["ahi_mae"] = float(np.mean(np.abs(pa[m] - ga[m])))
        m = sel & (hg > 0.5)
        if m.sum() > 1:
            pt, lo, hi = bootstrap_ci(pearson_r, pg[m], gg[m], n=boot)
            r["age_pearson_r"] = {"point": pt, "ci": [lo, hi]}
            r["age_mae"] = float(np.mean(np.abs(pg[m] - gg[m])))
        if len(he) and sel.shape[0] == len(he):
            m = sel & (he > 0.5)
            if m.sum() >= 1:
                yy = ye[m].reshape(-1); pp = pe[m].reshape(-1)
                if yy.sum() >= 1 and (yy == 0).sum() >= 1:
                    pt, lo, hi = bootstrap_ci(roc_auc, yy, pp, n=min(boot, 200))
                    r["event_auroc"] = {"point": pt, "ci": [lo, hi]}
        r["cindex"] = {}
        min_ev = getattr(cfg, "min_disease_events", 10)
        for d, name in enumerate(DISEASES):
            md = sel & (hd > 0.5) & (sm[:, d] > 0.5)
            n_ev = int(se[md, d].sum())
            if md.sum() > 2 and n_ev >= min_ev:
                pt, lo, hi = bootstrap_ci(concordance_index, pr[md, d], st[md, d], se[md, d], n=boot)
                r["cindex"][name] = {"point": pt, "ci": [lo, hi], "n_events": n_ev}
        valid = [v["point"] for v in r["cindex"].values() if np.isfinite(v["point"])]
        r["cindex_mean"] = float(np.mean(valid)) if valid else float("nan")
        return r

    res = metrics_for(np.ones(len(pa), bool)); res["tag"] = tag
    res["per_tier"] = {}
    for tier in sorted(set(tiers.tolist())):
        res["per_tier"][tier] = metrics_for(tiers == tier)
    preds = {"pa": pa, "ga": ga, "ha": ha, "pg": pg, "gg": gg, "hg": hg,
             "pr": pr, "st": st, "se": se, "sm": sm, "hd": hd,
             "pe": pe, "ye": ye, "he": he, "tiers": tiers}
    return res, preds


