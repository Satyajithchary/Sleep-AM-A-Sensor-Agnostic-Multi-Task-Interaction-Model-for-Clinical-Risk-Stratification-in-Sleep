"""
Paper figure generation: Kaplan-Meier survival curves (Fig. 5), the
reduced-configuration apnea-transfer plot (Fig. 2), and the per-disease
concordance forest plot (Fig. 4). Each is a no-op if matplotlib isn't
installed, so the rest of the pipeline never depends on it.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .config import LOG, DISEASES, N_DISEASES, plt
from .metrics import kaplan_meier

def plot_km(pr, st, se, sm, hd, out_dir, di=0):
    if plt is None:
        return
    m = (hd > 0.5) & (sm[:, di] > 0.5)
    if m.sum() < 4:
        return
    risk, t, e = pr[m, di], st[m, di], se[m, di]
    med = np.median(risk); hi, lo = risk >= med, risk < med
    fig, ax = plt.subplots(figsize=(6, 4))
    for grp, lab, c in [(hi, "High risk", "C3"), (lo, "Low risk", "C0")]:
        if grp.sum():
            ts, ss = kaplan_meier(t[grp], e[grp]); ax.step(ts, ss, where="post", label=lab, color=c)
    ax.set_title(f"Kaplan-Meier: {DISEASES[di]}"); ax.set_xlabel("Days")
    ax.set_ylabel("Survival probability"); ax.set_ylim(0, 1.02); ax.legend(); fig.tight_layout()
    p = Path(out_dir) / f"km_{DISEASES[di]}.png"; fig.savefig(p, dpi=120); plt.close(fig)
    LOG.info("saved %s", p)


def plot_crossdevice(preds, out_dir):
    """Fig 2: predicted vs reference AHI, per tier (scatter) + Bland-Altman."""
    if plt is None:
        return
    ha, pa, ga, tiers = preds["ha"], preds["pa"], preds["ga"], preds["tiers"]
    m = ha > 0.5
    if m.sum() < 3:
        return
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    colors = {"psg": "C0", "watch": "C3", "headband": "C2"}
    for tier in sorted(set(tiers[m].tolist())):
        s = m & (tiers == tier)
        if s.sum() < 1:
            continue
        ax1.scatter(ga[s], pa[s], s=10, alpha=0.5, color=colors.get(tier, "C7"),
                    label=f"{tier} (n={int(s.sum())})")
    lim = [0, float(np.nanpercentile(ga[m], 99)) + 5]
    ax1.plot(lim, lim, "k--", lw=1)
    ax1.set_xlabel("Reference AHI (events/h)"); ax1.set_ylabel("Predicted AHI")
    ax1.set_title("Predicted vs reference AHI"); ax1.legend(fontsize=8); ax1.set_xlim(lim); ax1.set_ylim(lim)
    mean_ab = (pa[m] + ga[m]) / 2; diff = pa[m] - ga[m]
    bias, sd = float(np.mean(diff)), float(np.std(diff))
    ax2.scatter(mean_ab, diff, s=10, alpha=0.5, color="C0")
    for y, ls in [(bias, "-"), (bias + 1.96 * sd, "--"), (bias - 1.96 * sd, "--")]:
        ax2.axhline(y, color="C3", ls=ls, lw=1)
    ax2.set_xlabel("Mean of predicted & reference"); ax2.set_ylabel("Predicted - reference")
    ax2.set_title(f"Bland-Altman (bias={bias:.1f}, SD={sd:.1f})")
    fig.tight_layout()
    p = Path(out_dir) / "fig2_crossdevice_ahi.png"; fig.savefig(p, dpi=120); plt.close(fig)
    LOG.info("saved %s", p)


def plot_forest(metrics, out_dir):
    """Fig 3b: per-disease C-index with bootstrap CI as a forest plot."""
    if plt is None:
        return
    ci = metrics.get("cindex", {})
    if not ci:
        return
    names = list(ci.keys()); y = np.arange(len(names))
    pts = [ci[n]["point"] for n in names]
    lo = [ci[n]["ci"][0] for n in names]; hi = [ci[n]["ci"][1] for n in names]
    fig, ax = plt.subplots(figsize=(6, 0.6 * len(names) + 1.5))
    ax.errorbar(pts, y, xerr=[np.array(pts) - np.array(lo), np.array(hi) - np.array(pts)],
                fmt="o", color="C0", capsize=3)
    ax.axvline(0.5, color="k", ls="--", lw=1)
    ax.set_yticks(y); ax.set_yticklabels([n.replace("_", " ") for n in names])
    ax.set_xlabel("Harrell C-index"); ax.set_xlim(0.4, 1.0)
    ax.set_title("Disease risk stratification"); fig.tight_layout()
    p = Path(out_dir) / "fig3_cindex_forest.png"; fig.savefig(p, dpi=120); plt.close(fig)
    LOG.info("saved %s", p)


def plot_ablation(abl, out_dir):
    """Fig 4: ablation deltas relative to the full model, per endpoint."""
    if plt is None or "full" not in abl:
        return
    def g(v, path):
        d = v
        for k in path:
            d = d.get(k, {}) if isinstance(d, dict) else {}
        return d if isinstance(d, (int, float)) else float("nan")
    keys = [("AHI r", ["ahi_pearson_r", "point"]), ("Age r", ["age_pearson_r", "point"]),
            ("Event AUROC", ["event_auroc", "point"]), ("C-index", ["cindex_mean"])]
    variants = [k for k in abl if k != "full"]
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(keys)); w = 0.8 / max(len(variants), 1)
    for i, var in enumerate(variants):
        deltas = [g(abl[var], p) - g(abl["full"], p) for _, p in keys]
        ax.bar(x + i * w, deltas, w, label=var)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(x + 0.4 - w / 2); ax.set_xticklabels([k for k, _ in keys])
    ax.set_ylabel("Change vs full model"); ax.set_title("Ablation: effect of removing each component")
    ax.legend(fontsize=8); fig.tight_layout()
    p = Path(out_dir) / "fig4_ablation.png"; fig.savefig(p, dpi=120); plt.close(fig)
    LOG.info("saved %s", p)


# ============================================================================
# 11. DATA ASSEMBLY + INSPECT
# ============================================================================

