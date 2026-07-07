"""
Human-readable dataset summaries (cohort sizes, label coverage) printed by
`--inspect` and at the start of a real run.
"""
from __future__ import annotations

import numpy as np

from .config import LOG
from .signal_utils import lookup_label

def summarize_dataset(ds):
    """Normalized coverage counts for the load report (no window loading)."""
    name, tier = ds.name, ds.tier
    nwin = len(ds)
    cov = getattr(ds, "cov", {}) or {}
    nrec = cov.get("n_records", nwin)
    d = {"name": name, "tier": tier, "windows": nwin, "records": nrec,
         "ahi": 0, "age": 0, "events": 0, "disease": 0,
         "ann_matched": cov.get("ann_matched"), "ann_missing": cov.get("ann_missing"),
         "expects_ann": bool(getattr(ds, "expects_annotation", False))}
    if name == "Stanford":
        d["ahi"] = cov.get("caisr", 0); d["events"] = cov.get("caisr", 0)
        d["age"] = cov.get("age", 0); d["disease"] = cov.get("omop", 0)
        return d
    labels = getattr(ds, "labels", {}); idx = getattr(ds, "index", [])
    seen = set()
    for entry in idx:
        pid = entry[1] if isinstance(entry, (tuple, list)) and len(entry) > 1 else \
              (entry if isinstance(entry, str) else None)
        if not isinstance(pid, str) or pid in seen:
            continue
        seen.add(pid)
        lab = lookup_label(labels, pid)
        if lab.get("ahi") is not None:
            d["ahi"] += 1
        if lab.get("age") is not None:
            d["age"] += 1
        sm = lab.get("surv_mask")
        if sm is not None and float(np.sum(sm)) > 0:
            d["disease"] += 1
    if d["expects_ann"] and d["ahi"] == 0 and d["ann_matched"]:
        d["ahi"] = d["ann_matched"]
    if d["expects_ann"] and d["ann_matched"]:
        d["events"] = d["ann_matched"]   # each XML-matched record yields event labels
    return d


def report_datasets(datasets):
    summaries = [summarize_dataset(ds) for ds in datasets]
    LOG.info("=" * 84)
    LOG.info("DATA LOADED: %d dataset(s)", len(datasets))
    LOG.info("  %-9s %-8s %8s %8s %9s %6s %6s %7s %8s",
             "dataset", "tier", "records", "windows", "annot",
             "ahi", "age", "events", "disease")
    tot = {"records": 0, "windows": 0, "ahi": 0, "age": 0, "events": 0, "disease": 0}
    tier_win = {}
    for s in summaries:
        annstr = (f"{s['ann_matched']}/{s['records']}"
                  if s["expects_ann"] and s["ann_matched"] is not None else "-")
        LOG.info("  %-9s %-8s %8d %8d %9s %6d %6d %7d %8d",
                 s["name"][:9], s["tier"], s["records"], s["windows"], annstr,
                 s["ahi"], s["age"], s["events"], s["disease"])
        for k in tot:
            tot[k] += s[k]
        tier_win[s["tier"]] = tier_win.get(s["tier"], 0) + s["windows"]
    LOG.info("  " + "-" * 74)
    LOG.info("  %-9s %-8s %8d %8d %9s %6d %6d %7d %8d", "TOTAL", "",
             tot["records"], tot["windows"], "-",
             tot["ahi"], tot["age"], tot["events"], tot["disease"])
    LOG.info("  windows per tier: %s",
             ", ".join(f"{k}={v}" for k, v in sorted(tier_win.items())))
    LOG.info("  (ahi/age/events/disease = #RECORDINGS carrying that label; "
             "each recording yields several windows)")
    ann_rows = [s for s in summaries if s["expects_ann"] and s["ann_matched"] is not None]
    if ann_rows:
        LOG.info("-" * 84)
        LOG.info("ANNOTATION COVERAGE (signal file <-> annotation file):")
        for s in ann_rows:
            LOG.info("  %-9s  matched=%-6d missing=%-6d  (of %d %s)",
                     s["name"], s["ann_matched"], s["ann_missing"], s["records"],
                     "CAISR csv" if s["name"] == "Stanford" else "NSRR xml")
    LOG.info("=" * 84)


