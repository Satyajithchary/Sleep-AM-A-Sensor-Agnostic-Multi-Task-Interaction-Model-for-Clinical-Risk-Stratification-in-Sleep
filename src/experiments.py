"""
Two paper-specific experiment drivers that sit on top of the standard
train/evaluate primitives:

  * `crossdevice_eval` -- Section IV-F/G: evaluate a fine-tuned model under
    controlled channel subsets (PSG / no-EEG / HR+resp / HR-only / resp-only)
    to trace Table VII/VIII and Fig. 2/3.
  * `run_ablations` -- Table VI: retrain short-budget variants (no
    pretraining, no modality dropout, single buffer pass, single-task heads,
    single cohort) under an identical protocol for direct comparison.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, ConcatDataset

from .config import LOG, plt
from .signal_utils import collate
from .models import SleepAM
from .datasets import split_dataset
from .train import train_pretrain, train_finetune, evaluate, banner
from .checkpoint import load_ckpt
from .visualize import plot_ablation

def crossdevice_eval(cfg, base_ds, device):
    """Headline transfer experiment: take the trained model and evaluate on the
    PSG test set while progressively hiding channels to mimic real device tiers
    (chest band, HR+respiration wearable, HR-only watch). Shows how much apnea /
    age / event signal survives to wearable-like inputs. No retraining."""
    out = Path(cfg.out_dir)
    model = SleepAM(cfg).to(device)
    bp = out / "best.pt"
    if not bp.exists():
        LOG.error("crossdevice_eval needs a trained %s; run finetune first.", bp); return
    load_ckpt(model, bp, device, restore_rng=False)
    _, _, te = split_dataset(base_ds, cfg.seed)
    te_dl = DataLoader(te, batch_size=cfg.batch_size, shuffle=False, collate_fn=collate,
                       num_workers=cfg.num_workers,
                       persistent_workers=cfg.num_workers > 0,
                       prefetch_factor=4 if cfg.num_workers > 0 else None,
                       pin_memory=device.type == "cuda")
    configs = {
        "PSG (all channels)": ["brain", "cardiac", "respiratory", "neuromuscular"],
        "No-EEG band": ["cardiac", "respiratory", "neuromuscular"],
        "HR + respiration": ["cardiac", "respiratory"],
        "HR only (watch-like)": ["cardiac"],
        "Respiration only": ["respiratory"],
    }
    rows = {}
    for label, keep in configs.items():
        res, _ = evaluate(model, te_dl, cfg, device, "test", boot=min(cfg.bootstrap, 200),
                          keep_hubs=keep)
        psg = res.get("per_tier", {}).get("psg", res)
        rows[label] = {
            "ahi_r": psg.get("ahi_pearson_r"), "ahi_mae": psg.get("ahi_mae"),
            "age_r": psg.get("age_pearson_r"), "event_auroc": psg.get("event_auroc"),
            "cindex": psg.get("cindex", {}), "cindex_mean": psg.get("cindex_mean"),
        }
        ar = rows[label]["ahi_r"]
        mi = rows[label]["cindex"].get("myocardial_infarction", {})
        LOG.info("[crossdevice] %-22s AHI r=%s | MI C-index=%s | C-index mean=%s", label,
                 round(ar["point"], 3) if isinstance(ar, dict) else ar,
                 round(mi["point"], 3) if isinstance(mi, dict) and "point" in mi else "n/a",
                 round(rows[label]["cindex_mean"], 3) if rows[label].get("cindex_mean") is not None
                 and np.isfinite(rows[label]["cindex_mean"]) else "n/a")
    json.dump(rows, open(out / "crossdevice.json", "w"), indent=2, default=float)

    if plt is not None:
        labels = list(configs.keys())
        ahi = [rows[l]["ahi_r"]["point"] if isinstance(rows[l]["ahi_r"], dict) else np.nan
               for l in labels]
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.bar(range(len(labels)), ahi, color="C0")
        ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=25, ha="right", fontsize=8)
        ax.set_ylabel("AHI Pearson r (PSG test)")
        ax.set_title("Apnea-burden transfer as channels are removed (device tiers)")
        fig.tight_layout()
        p = out / "fig5_crossdevice_degradation.png"; fig.savefig(p, dpi=120); plt.close(fig)
        LOG.info("saved %s", p)
        # survival (MI + mortality) C-index across configurations
        def cidx(l, d):
            v = rows[l]["cindex"].get(d, {})
            return v["point"] if isinstance(v, dict) and "point" in v else np.nan
        mi = [cidx(l, "myocardial_infarction") for l in labels]
        mo = [cidx(l, "all_cause_mortality") for l in labels]
        if np.isfinite(mi).any() or np.isfinite(mo).any():
            fig, ax = plt.subplots(figsize=(8, 4))
            x = np.arange(len(labels))
            ax.plot(x, mi, "o-", label="Myocardial infarction", color="C3")
            ax.plot(x, mo, "s-", label="All-cause mortality", color="C0")
            ax.axhline(0.5, color="k", ls="--", lw=1)
            ax.set_xticks(x); ax.set_xticklabels(labels, rotation=25, ha="right", fontsize=8)
            ax.set_ylabel("C-index (PSG test)"); ax.set_ylim(0.45, 1.0)
            ax.set_title("Cardiovascular risk transfer as channels are removed")
            ax.legend(fontsize=8); fig.tight_layout()
            p2 = out / "fig6_crossdevice_survival.png"; fig.savefig(p2, dpi=120); plt.close(fig)
            LOG.info("saved %s", p2)
    LOG.info("saved cross-device results -> %s", out / "crossdevice.json")
    return rows


def run_ablations(cfg, base_ds, device, pre_epochs=5, fine_epochs=10, boot=200):
    """Train + evaluate ablation variants and emit ablation.json + Fig 4.
    Budgets are deliberately short (configurable) so the whole table is one run."""
    from copy import deepcopy
    variants = {
        "full": {},
        "no_pretrain": {"skip_pretrain": True},
        "no_moddrop": {"modality_dropout": 0.0},
        "buffer_n1": {"n_passes": 1},
        "single_task": {"single_task": True},
        "single_cohort": {"cohort": "SHHS"},
    }

    def mkdl(d, sh):
        return DataLoader(d, batch_size=cfg.batch_size, shuffle=sh, collate_fn=collate,
                          num_workers=cfg.num_workers, drop_last=sh,
                          persistent_workers=cfg.num_workers > 0,
                          prefetch_factor=4 if cfg.num_workers > 0 else None,
                          pin_memory=device.type == "cuda")

    def train_eval(acfg, ds, skip_pretrain, tag):
        tr, va, te = split_dataset(ds, acfg.seed)
        tr_dl, te_dl = mkdl(tr, True), mkdl(te, False)
        model = SleepAM(acfg).to(device)
        if not skip_pretrain and pre_epochs > 0:
            opt = torch.optim.AdamW(model.parameters(), lr=acfg.lr, weight_decay=acfg.weight_decay)
            for ep in range(pre_epochs):
                loss = train_pretrain(model, tr_dl, acfg, device, opt, ep + 1)
                LOG.info("[%s|pretrain] ep %d/%d msm=%.4f", tag, ep + 1, pre_epochs, loss)
        opt = torch.optim.AdamW(model.parameters(), lr=acfg.lr, weight_decay=acfg.weight_decay)
        for ep in range(fine_epochs):
            loss, _ = train_finetune(model, tr_dl, acfg, device, opt, ep + 1)
            LOG.info("[%s|finetune] ep %d/%d loss=%.4f", tag, ep + 1, fine_epochs, loss)
        res, _ = evaluate(model, te_dl, acfg, device, "test", boot=boot)
        return res

    abl = {}
    for vname, opts in variants.items():
        banner(f"ABLATION: {vname}",
               f"pretrain={'no' if opts.get('skip_pretrain') else pre_epochs} "
               f"finetune={fine_epochs}  {opts}")
        acfg = deepcopy(cfg)
        acfg.modality_dropout = opts.get("modality_dropout", cfg.modality_dropout)
        acfg.n_passes = opts.get("n_passes", cfg.n_passes)
        ds = base_ds
        if "cohort" in opts:
            kids = [d for d in base_ds.datasets if getattr(d, "name", "") == opts["cohort"]]
            if not kids:
                LOG.warning("cohort %s not found; skipping variant", opts["cohort"]); continue
            ds = ConcatDataset(kids)

        if opts.get("single_task"):
            # train one model per task (other task losses zeroed) and take each
            # task's own metric -> isolates the benefit of multi-task sharing.
            combined = {"cindex": {}, "n": 0}
            tasks = [("ahi", dict(w_ahi=1.0, w_age=0.0, w_event=0.0, w_disease=0.0)),
                     ("age", dict(w_ahi=0.0, w_age=1.0, w_event=0.0, w_disease=0.0)),
                     ("event", dict(w_ahi=0.0, w_age=0.0, w_event=1.0, w_disease=0.0)),
                     ("disease", dict(w_ahi=0.0, w_age=0.0, w_event=0.0, w_disease=1.0))]
            for task, ws in tasks:
                tcfg = deepcopy(acfg)
                for k, v in ws.items():
                    setattr(tcfg, k, v)
                r = train_eval(tcfg, ds, opts.get("skip_pretrain", False), f"single_task:{task}")
                if task == "ahi":
                    combined["ahi_pearson_r"] = r.get("ahi_pearson_r"); combined["ahi_mae"] = r.get("ahi_mae")
                elif task == "age":
                    combined["age_pearson_r"] = r.get("age_pearson_r"); combined["age_mae"] = r.get("age_mae")
                elif task == "event":
                    combined["event_auroc"] = r.get("event_auroc")
                elif task == "disease":
                    combined["cindex"] = r.get("cindex", {}); combined["cindex_mean"] = r.get("cindex_mean")
            res = combined
        else:
            res = train_eval(acfg, ds, opts.get("skip_pretrain", False), vname)

        abl[vname] = res
        LOG.info("[%s] AHI r=%s Age r=%s Event AUROC=%s C-index=%.3f", vname,
                 res.get("ahi_pearson_r", {}).get("point") if res.get("ahi_pearson_r") else None,
                 res.get("age_pearson_r", {}).get("point") if res.get("age_pearson_r") else None,
                 res.get("event_auroc", {}).get("point") if res.get("event_auroc") else None,
                 res.get("cindex_mean", float("nan")))
        json.dump(abl, open(Path(cfg.out_dir) / "ablation.json", "w"), indent=2, default=float)
    plot_ablation(abl, cfg.out_dir)
    LOG.info("saved ablation -> %s", Path(cfg.out_dir) / "ablation.json")
    return abl


