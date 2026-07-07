#!/usr/bin/env python3
"""
baselines.py — comparison baselines for Sleep-AM.

Runs a ladder of models, from a trivial prior to a Transformer, on the SAME
datasets, the SAME subject-level splits, the SAME multi-task objective, and the
SAME evaluation (Pearson r for AHI/age, Harrell C-index for survival, all with
1000x bootstrap CIs) as main.py — so every number is directly comparable to
the main model. It does this by importing sleep_am and reusing its data layer,
training loop (train_finetune), and evaluate().

Baselines (basic -> advanced), selectable with --models:
  mean         Prior: predicts learned constants (~ train-set mean). Floor.
  linear       Pooled raw token features -> linear heads (linear/logistic reg).
  mlp          Pooled features -> 2-layer MLP.
  cnn          1D-CNN over the token sequence.
  lstm         Bidirectional LSTM over tokens.
  resnet       Residual 1D-CNN.
  transformer  Transformer encoder over tokens.

All baselines share one token embedder (per-hub linear on the raw samples of each
5 s token, masked-mean over present hubs -> [B, T, D]) and one multi-task head
block (AHI, age, per-token event, survival). Only the sequence model differs, so
the comparison isolates the effect of the temporal backbone.

Usage (after Stage-2 of the main model, same cache):
  python baselines.py \
      --base /media/data2/Sparse_SleepFM \
      --cache_dir /dev/shm/so1_cache \
      --num_workers 8 --batch_size 64 --fine_epochs 15 \
      --out_dir runs/baselines --models mean,linear,mlp,cnn,lstm,resnet,transformer

Then compare runs/baselines/baseline_metrics.json against the main model's
runs/full/metrics.json.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

import src as so

LOG = so.LOG
HUB_NAMES = so.HUB_NAMES
N_HUBS = so.N_HUBS
N_DISEASES = so.N_DISEASES
N_EVENT_CLASSES = so.N_EVENT_CLASSES


# --------------------------------------------------------------------------- #
#  Shared front-end: per-hub token embedding -> [B, T, D]
# --------------------------------------------------------------------------- #
class TokenEmbed(nn.Module):
    """Each present hub's raw window [B, C, T, S] is embedded per token by a
    hub-specific linear map on its C*S samples; present hubs are averaged."""

    def __init__(self, cfg, d=128):
        super().__init__()
        self.cfg = cfg
        self.d = d
        self.proj = nn.ModuleDict()
        for hub in HUB_NAMES:
            C = cfg.hub_specs[hub]["channels"]
            S = cfg.samples_per_token(hub)
            self.proj[hub] = nn.Linear(C * S, d)

    def forward(self, batch):
        sig = batch["signals"]
        pres = batch["presence"]                       # [B, N_HUBS]
        B = pres.size(0)
        T = self.cfg.tokens_per_window
        dev = pres.device
        acc = torch.zeros(B, T, self.d, device=dev)
        cnt = torch.zeros(B, 1, 1, device=dev) + 1e-6
        for hi, hub in enumerate(HUB_NAMES):
            x = sig.get(hub)
            if x is None:
                continue
            Bx, C, Tx, S = x.shape
            flat = x.permute(0, 2, 1, 3).reshape(Bx, Tx, C * S)   # [B, T, C*S]
            emb = self.proj[hub](flat)                            # [B, T, d]
            p = pres[:, hi].view(B, 1, 1)
            acc = acc + emb * p
            cnt = cnt + p
        return acc / cnt                                          # masked mean


class Heads(nn.Module):
    """Multi-task heads matching sleep_am's output contract."""

    def __init__(self, d):
        super().__init__()
        self.ahi = nn.Linear(d, 1)
        self.age = nn.Linear(d, 1)
        self.risk = nn.Linear(d, N_DISEASES)
        self.event = nn.Linear(d, N_EVENT_CLASSES)

    def forward(self, seq):                     # seq: [B, T, d]
        pooled = seq.mean(1)
        return {
            "ahi": self.ahi(pooled).squeeze(-1),
            "age": self.age(pooled).squeeze(-1),
            "risk": self.risk(pooled),
            "event_logits": self.event(seq),
        }


# --------------------------------------------------------------------------- #
#  Sequence backbones (all map [B, T, d] -> [B, T, d])
# --------------------------------------------------------------------------- #
class PriorEnc(nn.Module):                       # ignores signal -> heads' bias
    def forward(self, z):
        return torch.zeros_like(z)


class IdentityEnc(nn.Module):
    def forward(self, z):
        return z


class MLPEnc(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))

    def forward(self, z):
        return self.net(z)


class CNNEnc(nn.Module):
    def __init__(self, d, k=5, n=3):
        super().__init__()
        layers = []
        for _ in range(n):
            layers += [nn.Conv1d(d, d, k, padding=k // 2), nn.GELU(), nn.BatchNorm1d(d)]
        self.net = nn.Sequential(*layers)

    def forward(self, z):
        return self.net(z.transpose(1, 2)).transpose(1, 2)


class LSTMEnc(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.lstm = nn.LSTM(d, d // 2, num_layers=2, batch_first=True, bidirectional=True)

    def forward(self, z):
        out, _ = self.lstm(z)
        return out


class ResBlock(nn.Module):
    def __init__(self, d, k=5):
        super().__init__()
        self.c1 = nn.Conv1d(d, d, k, padding=k // 2)
        self.c2 = nn.Conv1d(d, d, k, padding=k // 2)
        self.b1 = nn.BatchNorm1d(d)
        self.b2 = nn.BatchNorm1d(d)

    def forward(self, x):
        h = F.gelu(self.b1(self.c1(x)))
        h = self.b2(self.c2(h))
        return F.gelu(x + h)


class ResNetEnc(nn.Module):
    def __init__(self, d, n=3):
        super().__init__()
        self.blocks = nn.Sequential(*[ResBlock(d) for _ in range(n)])

    def forward(self, z):
        return self.blocks(z.transpose(1, 2)).transpose(1, 2)


class TransformerEnc(nn.Module):
    def __init__(self, d, heads=4, layers=3, max_t=512):
        super().__init__()
        layer = nn.TransformerEncoderLayer(
            d, heads, dim_feedforward=2 * d, batch_first=True, activation="gelu")
        self.net = nn.TransformerEncoder(layer, layers)
        self.pos = nn.Parameter(torch.randn(1, max_t, d) * 0.02)

    def forward(self, z):
        T = z.size(1)
        return self.net(z + self.pos[:, :T])


class Baseline(nn.Module):
    def __init__(self, cfg, encoder, d=128):
        super().__init__()
        self.embed = TokenEmbed(cfg, d)
        self.encoder = encoder
        self.heads = Heads(d)

    def forward(self, batch, mode="finetune", mask=None):
        z = self.embed(batch)
        z = self.encoder(z)
        return self.heads(z)


_ENCODERS = {
    "mean": lambda d: PriorEnc(),
    "linear": lambda d: IdentityEnc(),
    "mlp": lambda d: MLPEnc(d),
    "cnn": lambda d: CNNEnc(d),
    "lstm": lambda d: LSTMEnc(d),
    "resnet": lambda d: ResNetEnc(d),
    "transformer": lambda d: TransformerEnc(d),
}


def build_baseline(name, cfg, d=128):
    if name not in _ENCODERS:
        raise ValueError(f"unknown baseline '{name}'; choices: {list(_ENCODERS)}")
    return Baseline(cfg, _ENCODERS[name](d), d)


# --------------------------------------------------------------------------- #
#  Reporting
# --------------------------------------------------------------------------- #
def _pt(metric):
    return metric["point"] if isinstance(metric, dict) else metric


def summarize(name, res):
    o = res
    ahi = _pt(o.get("ahi_pearson_r", float("nan")))
    age = _pt(o.get("age_pearson_r", float("nan")))
    cidx = o.get("cindex_mean", float("nan"))
    watch = res.get("per_tier", {}).get("watch", {})
    ahi_watch = _pt(watch.get("ahi_pearson_r", float("nan")))
    return {
        "ahi_r": ahi, "ahi_mae": o.get("ahi_mae", float("nan")),
        "age_r": age, "age_mae": o.get("age_mae", float("nan")),
        "event_auroc": _pt(o.get("event_auroc", float("nan"))),
        "cindex_mean": cidx, "ahi_r_watch": ahi_watch,
    }


def print_table(results):
    LOG.info("=" * 90)
    LOG.info("BASELINE COMPARISON (test set, overall)")
    LOG.info("%-12s | %7s | %7s | %7s | %8s | %10s | %9s", "model",
             "AHI r", "AHI MAE", "Age r", "Age MAE", "Event AUROC", "C-index")
    LOG.info("-" * 90)
    for name, res in results.items():
        s = summarize(name, res)
        LOG.info("%-12s | %7.3f | %7.2f | %7.3f | %8.2f | %10.3f | %9.3f", name,
                 s["ahi_r"], s["ahi_mae"], s["age_r"], s["age_mae"],
                 s["event_auroc"], s["cindex_mean"])
    LOG.info("=" * 90)


# --------------------------------------------------------------------------- #
#  Main
# --------------------------------------------------------------------------- #
def main(argv=None):
    ap = argparse.ArgumentParser(description="Sleep-AM baselines")
    ap.add_argument("--base", default="/media/data2/Sparse_SleepFM")
    ap.add_argument("--cache_dir", default=None)
    ap.add_argument("--out_dir", default="runs/baselines")
    ap.add_argument("--models", default="mean,linear,mlp,cnn,lstm,resnet,transformer")
    ap.add_argument("--fine_epochs", type=int, default=15)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--num_workers", type=int, default=8)
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--no_cache", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args(argv)

    paths = so.Paths(base=args.base)
    cfg = so.Config(paths=paths, out_dir=args.out_dir)
    if args.smoke:
        cfg.apply_smoke()
    else:
        cfg.batch_size = args.batch_size
        cfg.num_workers = args.num_workers
        cfg.bootstrap = args.bootstrap
    cfg.fine_epochs = args.fine_epochs
    cfg.lr = args.lr
    cfg.seed = args.seed
    if args.cache_dir:
        cfg.cache_dir = args.cache_dir
    if args.no_cache:
        cfg.use_cache = False

    so.set_seed(cfg.seed)
    so.setup_logging(cfg.out_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    LOG.info("baselines | device=%s | models=%s", device.type, args.models)

    ds = so.build_datasets(cfg)
    tr, va, te = so.split_dataset(ds, cfg.seed)
    LOG.info("split: train=%d val=%d test=%d | params D=%d", len(tr), len(va), len(te), args.d)

    def dl(d, sh):
        return DataLoader(d, batch_size=cfg.batch_size, shuffle=sh, collate_fn=so.collate,
                          num_workers=cfg.num_workers, drop_last=sh,
                          persistent_workers=cfg.num_workers > 0,
                          prefetch_factor=4 if cfg.num_workers > 0 else None,
                          pin_memory=device.type == "cuda")

    tr_dl, te_dl = dl(tr, True), dl(te, False)
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    results = {}
    for name in [m.strip() for m in args.models.split(",") if m.strip()]:
        LOG.info("=" * 70)
        LOG.info("BASELINE: %s", name)
        model = build_baseline(name, cfg, args.d).to(device)
        n_params = sum(p.numel() for p in model.parameters())
        LOG.info("  params: %.2fM", n_params / 1e6)
        opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        stage_t0 = time.time()
        for ep in range(cfg.fine_epochs):
            t0 = time.time()
            loss, logs = so.train_finetune(model, tr_dl, cfg, device, opt, ep + 1)
            LOG.info("[%s] epoch %d/%d loss=%.4f %s (%.0fs)", name, ep + 1, cfg.fine_epochs,
                     loss, {k: round(v, 3) for k, v in logs.items() if k != "total"},
                     time.time() - t0)
        LOG.info("[%s] training done in %.0fs; evaluating (bootstrap=%d)...",
                 name, time.time() - stage_t0, cfg.bootstrap)
        res, _ = so.evaluate(model, te_dl, cfg, device, "test")
        results[name] = res
        s = summarize(name, res)
        LOG.info("[%s] AHI r=%.3f | Age r=%.3f | C-index=%.3f | watch AHI r=%.3f",
                 name, s["ahi_r"], s["age_r"], s["cindex_mean"], s["ahi_r_watch"])
        torch.save(model.state_dict(), out / f"baseline_{name}.pt")
        json.dump(results, open(out / "baseline_metrics.json", "w"), indent=2, default=float)

    print_table(results)
    LOG.info("saved -> %s", out / "baseline_metrics.json")


if __name__ == "__main__":
    main()