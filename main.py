#!/usr/bin/env python3
"""
Sleep-AM: entry point.

Orchestrates the two-stage pipeline (Stage 1 masked-signal pretraining,
Stage 2 multi-task fine-tuning), final bootstrap test evaluation, and the
paper-specific experiment drivers (--ablation, --crossdevice_eval).

Quick start
-----------
  python main.py --smoke                                  # synthetic, seconds, no data needed
  python main.py --inspect                                 # scan folders, print what's found
  python main.py --base /path/to/data                       # real run, all cohorts

See `--help` for the full flag list (path overrides, resume/checkpointing,
architecture and training hyperparameters, ablation/cross-device modes).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.config import LOG, Paths, Config, mne, h5py, pd, sksurv, plt, set_seed, pick_device, setup_logging
from src.config import DISEASES
from src.signal_utils import collate
from src.datasets import build_datasets, split_dataset
from src.caching import _cfg_cache_sig, cache_selfcheck, preprocess_cache
from src.models import SleepAM
from src.train import train_pretrain, train_finetune, evaluate, banner, _fmt_hms
from src.checkpoint import save_ckpt, load_ckpt, prune_snapshots
from src.visualize import plot_km, plot_crossdevice, plot_forest
from src.experiments import crossdevice_eval, run_ablations
from src.preprocessing import inspect_paths

def main(argv=None):
    ap = argparse.ArgumentParser(description="Sleep-AM multi-dataset pipeline")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--inspect", action="store_true", help="scan folders and exit")
    ap.add_argument("--base", default="/media/data2/Sparse_SleepFM")
    ap.add_argument("--stanford_psg", default=None)
    ap.add_argument("--stanford_omop", default=None)
    ap.add_argument("--dreem", default=None)
    ap.add_argument("--michigan", default=None)
    ap.add_argument("--shhs", default=None)
    ap.add_argument("--mesa", default=None)
    ap.add_argument("--mros", default=None)
    ap.add_argument("--out_dir", default="runs/default")
    ap.add_argument("--stage", default="all", choices=["all", "pretrain", "finetune", "eval"])
    ap.add_argument("--resume", default=None,
                    help="explicit checkpoint path to load before training")
    ap.add_argument("--no_resume", action="store_true",
                    help="disable auto-resume (always train from scratch)")
    ap.add_argument("--fresh", action="store_true",
                    help="ignore ALL existing checkpoints in out_dir and retrain")
    ap.add_argument("--force_pretrain", action="store_true",
                    help="redo Stage 1 even if pretrained.pt exists")
    ap.add_argument("--ckpt_every", type=int, default=None,
                    help="save a numbered finetune snapshot every N epochs")
    ap.add_argument("--keep_last", type=int, default=None,
                    help="how many numbered snapshots to keep (0 = keep all)")
    ap.add_argument("--test_ckpt", default=None, choices=["best", "last"],
                    help="which checkpoint to evaluate on test (default best)")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--pre_epochs", type=int, default=None)
    ap.add_argument("--fine_epochs", type=int, default=None)
    ap.add_argument("--token_transformer", action="store_true",
                    help="add a per-hub Transformer over tokens (temporal; helps AHI/events)")
    ap.add_argument("--modality_dropout", type=float, default=None,
                    help="override fine-tuning modality-dropout probability (e.g. 0.0)")
    ap.add_argument("--batch_size", type=int, default=None)
    ap.add_argument("--bootstrap", type=int, default=None)
    ap.add_argument("--max_per_dataset", type=int, default=None)
    ap.add_argument("--num_workers", type=int, default=None)
    ap.add_argument("--max_windows_per_record", type=int, default=None)
    ap.add_argument("--window_stride_seconds", type=int, default=None)
    ap.add_argument("--no_sliding", action="store_true", help="one window per recording")
    ap.add_argument("--log_every", type=int, default=None)
    ap.add_argument("--preprocess", action="store_true",
                    help="fill the window cache sequentially first (recommended on HDD)")
    ap.add_argument("--cache_dir", default=None, help="where to store decoded windows (use SSD/NVMe)")
    ap.add_argument("--no_cache", action="store_true", help="disable the window cache")
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--ablation", action="store_true",
                    help="run the ablation study (Table IV + Fig 4) and exit")
    ap.add_argument("--crossdevice_eval", action="store_true",
                    help="evaluate the trained model on PSG test under wearable-like "
                         "channel subsets (Fig 5) and exit")
    ap.add_argument("--abl_pre_epochs", type=int, default=5)
    ap.add_argument("--abl_fine_epochs", type=int, default=10)
    args = ap.parse_args(argv)

    paths = Paths(base=args.base, stanford_psg=args.stanford_psg,
                  stanford_omop=args.stanford_omop, dreem=args.dreem,
                  michigan=args.michigan, shhs=args.shhs, mesa=args.mesa, mros=args.mros)
    cfg = Config(paths=paths, out_dir=args.out_dir, stage=args.stage,
                 resume=args.resume, device=args.device, seed=args.seed)
    if args.smoke:
        cfg.apply_smoke()
    if args.token_transformer:
        cfg.token_transformer = True
    if args.modality_dropout is not None:
        cfg.modality_dropout = args.modality_dropout
    for k in ["pre_epochs", "fine_epochs", "batch_size", "bootstrap", "max_per_dataset",
              "num_workers", "max_windows_per_record", "window_stride_seconds", "log_every",
              "ckpt_every", "keep_last", "test_ckpt"]:
        v = getattr(args, k)
        if v is not None:
            setattr(cfg, k, v)
    if args.no_sliding:
        cfg.sliding_windows = False
    if args.cache_dir is not None:
        cfg.cache_dir = args.cache_dir
    if args.no_cache:
        cfg.use_cache = False
    if args.force_pretrain:
        cfg.force_pretrain = True
    if args.no_resume:
        cfg.auto_resume = False
    if args.fresh:
        cfg.auto_resume = False
        cfg.force_pretrain = True

    setup_logging(cfg.out_dir)
    set_seed(cfg.seed)

    if args.inspect:
        inspect_paths(cfg)
        return

    device = pick_device(cfg.device)
    LOG.info("=" * 70)
    LOG.info("Sleep-AM | device=%s | smoke=%s | stage=%s | base=%s",
             device, cfg.smoke, cfg.stage, cfg.paths.base)
    LOG.info("libs: mne=%s h5py=%s pandas=%s sksurv=%s matplotlib=%s",
             mne is not None, h5py is not None, pd is not None, sksurv is not None, plt is not None)
    if mne is None:
        LOG.warning("!" * 70)
        LOG.warning("mne NOT installed -> ALL EDF datasets (Stanford/SHHS/MESA/MrOS) will")
        LOG.warning("be SKIPPED (no signals). Install it:  pip install mne")
        LOG.warning("!" * 70)
    if h5py is None:
        LOG.warning("h5py NOT installed -> Dreem (.h5) skipped.  Install:  pip install h5py")
    if not cfg.smoke:
        for k, p in cfg.paths.resolved().items():
            LOG.info("  path[%-14s] = %s", k, p if p else "NOT FOUND")
    LOG.info("=" * 70)

    LOG.info("scanning datasets (this can take a few minutes for EDF headers)...")
    ds = build_datasets(cfg)
    LOG.info("total windows: %d", len(ds))
    if cfg.use_cache and not cfg.smoke:
        LOG.info("window cache: %s (sig=%s)",
                 cfg.cache_dir or str(Path(cfg.paths.base) / "PROCESSED" / "so1_cache"),
                 _cfg_cache_sig(cfg))
        cache_selfcheck([d for d in (ds.datasets if hasattr(ds, "datasets") else [ds])], cfg)

    if args.preprocess:
        # preprocess each dataset (file-grouped) then STOP -- do not fall through
        preprocess_cache([d for d in (ds.datasets if hasattr(ds, "datasets") else [ds])], cfg)
        LOG.info("Preprocessing finished. Now run training WITHOUT --preprocess, e.g. "
                 "--stage pretrain --pre_epochs 20, then --stage finetune --fine_epochs 40.")
        return

    if args.crossdevice_eval:
        crossdevice_eval(cfg, ds, device)
        return

    if args.ablation:
        run_ablations(cfg, ds, device,
                      pre_epochs=args.abl_pre_epochs, fine_epochs=args.abl_fine_epochs,
                      boot=min(cfg.bootstrap, 200))
        return

    tr, va, te = split_dataset(ds, cfg.seed)
    LOG.info("split: train=%d val=%d test=%d", len(tr), len(va), len(te))
    pin = (device.type == "cuda")
    dl = lambda d, sh: DataLoader(d, batch_size=cfg.batch_size, shuffle=sh,
                                  collate_fn=collate, num_workers=cfg.num_workers,
                                  pin_memory=pin,
                                  persistent_workers=(cfg.num_workers > 0),
                                  prefetch_factor=(4 if cfg.num_workers > 0 else None))
    tr_dl, va_dl, te_dl = dl(tr, True), dl(va, False), dl(te, False)

    out = Path(cfg.out_dir); out.mkdir(parents=True, exist_ok=True)
    model = SleepAM(cfg).to(device)
    LOG.info("parameters: %.2fM", sum(p.numel() for p in model.parameters()) / 1e6)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    pre_path = out / "pretrained.pt"
    pre_last = out / "pretrain_last.pt"
    ft_last = out / "finetune_last.pt"
    best_path = out / "best.pt"
    final_path = out / "finetuned.pt"

    # explicit checkpoint to start from (model + optimizer)
    if cfg.resume and cfg.resume not in ("auto",):
        load_ckpt(model, cfg.resume, device, opt)

    # ---------------- Stage 1: pretraining ----------------
    if cfg.stage in ("all", "pretrain"):
        if pre_path.exists() and cfg.auto_resume and not cfg.force_pretrain:
            LOG.info("Stage 1: found %s -> loading, skipping pretraining "
                     "(use --force_pretrain to redo)", pre_path.name)
            load_ckpt(model, pre_path, device, opt, restore_rng=False)
        else:
            banner("STAGE 1 / 2 : MASKED SIGNAL-MODELING (pretraining)",
                   f"epochs={cfg.pre_epochs}  batches/epoch={len(tr_dl)}  "
                   f"batch_size={cfg.batch_size}  device={device.type}",
                   f"train windows={len(tr)}  workers={cfg.num_workers}")
            start = 0
            if cfg.auto_resume and not cfg.force_pretrain and pre_last.exists():
                ck = load_ckpt(model, pre_last, device, opt)
                start = int(ck["extra"].get("epoch", 0))
                LOG.info("resuming pretrain at epoch %d/%d", start + 1, cfg.pre_epochs)
            stage_t0 = time.time()
            for ep in range(start, cfg.pre_epochs):
                t0 = time.time(); loss = train_pretrain(model, tr_dl, cfg, device, opt, ep + 1)
                done = ep + 1 - start
                stage_eta = (time.time() - stage_t0) / max(done, 1) * (cfg.pre_epochs - ep - 1)
                LOG.info("[pretrain] EPOCH %d/%d done  msm=%.4f  (%.0fs/epoch)  stage ETA %s",
                         ep + 1, cfg.pre_epochs, loss, time.time() - t0, _fmt_hms(stage_eta))
                save_ckpt(model, opt, cfg, pre_last,
                          {"stage": "pretrain", "epoch": ep + 1, "loss": loss})
            save_ckpt(model, opt, cfg, pre_path, {"stage": "pretrain", "epoch": cfg.pre_epochs})
            LOG.info("Stage 1 complete in %s. Saved %s",
                     _fmt_hms(time.time() - stage_t0), pre_path.name)

    # ---------------- Stage 2: fine-tuning ----------------
    if cfg.stage in ("all", "finetune"):
        banner("STAGE 2 / 2 : MULTI-TASK FINE-TUNING",
               f"epochs={cfg.fine_epochs}  batches/epoch={len(tr_dl)}  "
               f"batch_size={cfg.batch_size}  device={device.type}",
               "heads: apnea burden, physiological age, respiratory events, disease risk")
        opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        best, start = float("inf"), 0
        if cfg.auto_resume and ft_last.exists():
            ck = load_ckpt(model, ft_last, device, opt)
            start = int(ck["extra"].get("epoch", 0))
            best = float(ck["extra"].get("best", best))
            LOG.info("resuming finetune at epoch %d/%d (best loss=%.4f)",
                     start + 1, cfg.fine_epochs, best)
        stage_t0 = time.time()
        for ep in range(start, cfg.fine_epochs):
            t0 = time.time(); loss, logs = train_finetune(model, tr_dl, cfg, device, opt, ep + 1)
            vm, _ = evaluate(model, va_dl, cfg, device, "val", boot=0)
            done = ep + 1 - start
            stage_eta = (time.time() - stage_t0) / max(done, 1) * (cfg.fine_epochs - ep - 1)
            is_best = loss < best
            if is_best:
                best = loss
            LOG.info("[finetune] EPOCH %d/%d done  loss=%.4f %s  val_cidx=%s%s  "
                     "(%.0fs/epoch)  stage ETA %s",
                     ep + 1, cfg.fine_epochs, loss,
                     {k: round(v, 3) for k, v in logs.items() if k != "total"},
                     round(vm.get("cindex_mean", float("nan")), 4),
                     "  *best*" if is_best else "", time.time() - t0, _fmt_hms(stage_eta))
            # rolling checkpoint every epoch (enables exact resume)
            save_ckpt(model, opt, cfg, ft_last,
                      {"stage": "finetune", "epoch": ep + 1, "best": best, "val": vm})
            # periodic numbered snapshot (keep last K)
            if cfg.ckpt_every > 0 and (ep + 1) % cfg.ckpt_every == 0:
                save_ckpt(model, opt, cfg, out / f"finetune_ep{ep + 1}.pt",
                          {"stage": "finetune", "epoch": ep + 1, "val": vm})
                prune_snapshots(out, "finetune_ep", cfg.keep_last)
            if is_best:
                save_ckpt(model, opt, cfg, best_path,
                          {"stage": "finetune", "epoch": ep + 1, "best": best, "val": vm})
        save_ckpt(model, opt, cfg, final_path, {"stage": "finetune", "epoch": cfg.fine_epochs})
        LOG.info("Stage 2 complete in %s. Saved %s (best) and %s (final).",
                 _fmt_hms(time.time() - stage_t0), best_path.name, final_path.name)

    # ---------------- Final TEST evaluation ----------------
    if cfg.stage not in ("all", "finetune"):
        LOG.info("stage=%s -> skipping test evaluation (task heads are only trained "
                 "in fine-tuning). Run --stage finetune to evaluate.", cfg.stage)
        LOG.info("DONE. Outputs in %s", cfg.out_dir)
        return
    if cfg.test_ckpt == "best" and best_path.exists():
        LOG.info("loading best checkpoint for test evaluation")
        load_ckpt(model, best_path, device, restore_rng=False)
    banner("FINAL TEST EVALUATION",
           f"test windows={len(te)}  bootstrap={cfg.bootstrap}x  "
           "(this runs the full bootstrap and may take several minutes)")
    metrics, preds = evaluate(model, te_dl, cfg, device, "test")
    LOG.info("OVERALL  AHI r=%s  Age r=%s  Event AUROC=%s  C-index mean=%s",
             metrics.get("ahi_pearson_r"), metrics.get("age_pearson_r"),
             metrics.get("event_auroc"),
             round(metrics.get("cindex_mean", float("nan")), 4))
    for name, v in metrics.get("cindex", {}).items():
        LOG.info("   C-index[%-26s]=%.3f CI[%.3f,%.3f]", name, v["point"], v["ci"][0], v["ci"][1])
    for tier, tm in metrics.get("per_tier", {}).items():
        ar = tm.get("ahi_pearson_r", {}).get("point") if tm.get("ahi_pearson_r") else None
        LOG.info("TIER[%-8s] n=%d AHI r=%s C-index mean=%s", tier, tm["n"], ar,
                 round(tm.get("cindex_mean", float("nan")), 4))

    with open(Path(cfg.out_dir) / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    LOG.info("saved metrics -> %s", Path(cfg.out_dir) / "metrics.json")
    # figures for the paper
    for di in [DISEASES.index("stroke"), DISEASES.index("all_cause_mortality")]:
        plot_km(preds["pr"], preds["st"], preds["se"], preds["sm"], preds["hd"], cfg.out_dir, di)
    plot_crossdevice(preds, cfg.out_dir)          # Fig 2
    plot_forest(metrics, cfg.out_dir)             # Fig 3b
    np.savez(Path(cfg.out_dir) / "test_predictions.npz",
             **{k: np.asarray(v) for k, v in preds.items()})
    LOG.info("DONE. Outputs in %s", cfg.out_dir)
    return metrics


if __name__ == "__main__":
    main()
