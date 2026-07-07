"""
Sleep-AM package.

`__init__.py` re-exports the flat surface that the standalone comparison
scripts (`baselines.py`, `foundation_probe.py`) import as `import src as so`,
mirroring the attribute names they used against the original single-file
`sleep_am.py` reference implementation.
"""
from .config import (
    LOG, DISEASES, N_DISEASES, EVENT_CLASSES, N_EVENT_CLASSES,
    HUB_BASE, HUB_NAMES, N_HUBS, DEVICE_HUBS, ICD10_PREFIXES, NAME_KEYWORDS,
    Paths, Config, set_seed, pick_device, setup_logging, map_channel,
    mne, h5py, pd, sksurv, plt,
)
from .signal_utils import (
    anti_alias_downsample, zscore, empty_signals, collate, find_col,
    lookup_label, read_concat_csv, to_days,
)
from .caching import _cfg_cache_sig, cache_window_path, cache_selfcheck, preprocess_cache
from .datasets import build_datasets, split_dataset
from .models import SleepAM, cox_ph_loss, multitask_loss, msm_loss
from .metrics import pearson_r, roc_auc, concordance_index, bootstrap_ci, kaplan_meier
from .train import move_batch, apply_modality_dropout, train_pretrain, train_finetune, evaluate
from .checkpoint import save_ckpt, load_ckpt, prune_snapshots
from .visualize import plot_km, plot_crossdevice, plot_forest, plot_ablation
from .preprocessing import inspect_paths
from .reporting import summarize_dataset, report_datasets

__all__ = [
    "LOG", "DISEASES", "N_DISEASES", "EVENT_CLASSES", "N_EVENT_CLASSES",
    "HUB_BASE", "HUB_NAMES", "N_HUBS", "DEVICE_HUBS", "ICD10_PREFIXES", "NAME_KEYWORDS",
    "Paths", "Config", "set_seed", "pick_device", "setup_logging", "map_channel",
    "mne", "h5py", "pd", "sksurv", "plt",
    "anti_alias_downsample", "zscore", "empty_signals", "collate", "find_col",
    "lookup_label", "read_concat_csv", "to_days",
    "_cfg_cache_sig", "cache_window_path", "cache_selfcheck", "preprocess_cache",
    "build_datasets", "split_dataset",
    "SleepAM", "cox_ph_loss", "multitask_loss", "msm_loss",
    "pearson_r", "roc_auc", "concordance_index", "bootstrap_ci", "kaplan_meier",
    "move_batch", "apply_modality_dropout", "train_pretrain", "train_finetune", "evaluate",
    "save_ckpt", "load_ckpt", "prune_snapshots",
    "plot_km", "plot_crossdevice", "plot_forest", "plot_ablation",
    "inspect_paths", "summarize_dataset", "report_datasets",
]
