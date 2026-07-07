"""
Configuration, domain definitions, and path auto-discovery for Sleep-AM.

This module is the foundation the rest of the package imports from: optional
third-party libraries (probed defensively so the pipeline degrades gracefully
instead of crashing), the clinical/label vocabulary, the dataclass configs
(`Paths`, `Config`), and small process-level utilities (seeding, device
selection, logging setup).
"""
from __future__ import annotations

import logging
import random
import sys
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch


def _try_import(name):
    try:
        return __import__(name)
    except Exception:
        return None


mne = _try_import("mne")
h5py = _try_import("h5py")
pd = _try_import("pandas")
try:
    from sksurv.metrics import concordance_index_censored as _sksurv_cindex
    sksurv = True
except Exception:
    _sksurv_cindex, sksurv = None, None
plt = None
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except Exception:
    plt = None

warnings.filterwarnings("ignore")
LOG = logging.getLogger("sleep_am")

mne = _try_import("mne")
h5py = _try_import("h5py")
pd = _try_import("pandas")
try:
    from sksurv.metrics import concordance_index_censored as _sksurv_cindex
    sksurv = True
except Exception:
    _sksurv_cindex, sksurv = None, None
plt = None
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except Exception:
    plt = None

warnings.filterwarnings("ignore")
LOG = logging.getLogger("sleep_o1")


# ============================================================================
# 0. DOMAIN DEFINITIONS
# ============================================================================

DISEASES: List[str] = [
    "hypertension", "type2_diabetes", "congestive_heart_failure",
    "myocardial_infarction", "stroke", "chronic_kidney_disease",
    "atrial_fibrillation", "dementia", "asthma_copd", "all_cause_mortality",
]
N_DISEASES = len(DISEASES)

EVENT_CLASSES: List[str] = ["none", "apnea", "hypopnea"]
N_EVENT_CLASSES = len(EVENT_CLASSES)

HUB_BASE: Dict[str, Dict[str, int]] = {
    "brain":         dict(channels=4, fs=100),
    "cardiac":       dict(channels=1, fs=100),
    "respiratory":   dict(channels=2, fs=10),
    "neuromuscular": dict(channels=3, fs=10),
}
HUB_NAMES: List[str] = list(HUB_BASE.keys())
N_HUBS = len(HUB_NAMES)

DEVICE_HUBS: Dict[str, List[str]] = {
    "psg":      ["brain", "cardiac", "respiratory", "neuromuscular"],
    "headband": ["brain", "cardiac", "neuromuscular"],
    "watch":    ["cardiac", "neuromuscular"],
}

# ICD-10 prefix sets are far more robust than OMOP concept-ids for a custom
# diagnostic export.  >>> CONFIRM these against your coding system if needed.
ICD10_PREFIXES: Dict[str, List[str]] = {
    "hypertension":             ["I10", "I11", "I12", "I13", "I15"],
    "type2_diabetes":           ["E11"],
    "congestive_heart_failure": ["I50"],
    "myocardial_infarction":    ["I21", "I22", "I252"],
    "stroke":                   ["I60", "I61", "I62", "I63", "I64", "G45"],
    "chronic_kidney_disease":   ["N18"],
    "atrial_fibrillation":      ["I48"],
    "dementia":                 ["F00", "F01", "F02", "F03", "G30"],
    "asthma_copd":              ["J44", "J45", "J41", "J42", "J43"],
    "all_cause_mortality":      [],
}
NAME_KEYWORDS: Dict[str, List[str]] = {
    "hypertension":             ["hypertens"],
    "type2_diabetes":           ["type 2 diab", "type ii diab", "t2dm", "diabetes mellitus type 2"],
    "congestive_heart_failure": ["heart failure", "chf", "cardiac failure"],
    "myocardial_infarction":    ["myocardial infarct", "stemi", "nstemi"],
    "stroke":                   ["stroke", "cerebral infarct", "intracerebral h", "cva"],
    "chronic_kidney_disease":   ["chronic kidney", "ckd", "chronic renal"],
    "atrial_fibrillation":      ["atrial fibrill", "afib", "a-fib"],
    "dementia":                 ["dementia", "alzheimer", "cognitive decline"],
    "asthma_copd":              ["asthma", "copd", "chronic obstructive"],
    "all_cause_mortality":      [],
}

# EDF channel-name substring -> hub. Longest key wins (spo2 beats o2).
CHANNEL_ALIASES: Dict[str, str] = {
    "airflow": "respiratory", "cannula": "respiratory", "spo2": "respiratory",
    "sao2": "respiratory", "thor": "respiratory", "abdo": "respiratory",
    "chest": "respiratory", "resp": "respiratory", "flow": "respiratory",
    "air": "respiratory",
    "ekg": "cardiac", "ecg": "cardiac", "pleth": "cardiac", "pulse": "cardiac",
    "heart": "cardiac", "h.r.": "cardiac", "ppg": "cardiac", "hr": "cardiac",
    "eeg": "brain", "eog": "brain", "fpz": "brain", "cz": "brain",
    "c3": "brain", "c4": "brain", "f3": "brain", "f4": "brain",
    "o1": "brain", "o2": "brain", "a1": "brain", "a2": "brain",
    "emg": "neuromuscular", "chin": "neuromuscular", "leg": "neuromuscular",
    "accel": "neuromuscular", "acc": "neuromuscular", "activity": "neuromuscular",
    "motion": "neuromuscular",
}
_ALIAS_KEYS_SORTED = sorted(CHANNEL_ALIASES, key=len, reverse=True)


def map_channel(name: str) -> Optional[str]:
    n = name.lower()
    for k in _ALIAS_KEYS_SORTED:
        if k in n:
            return CHANNEL_ALIASES[k]
    return None


# ============================================================================
# 1. PATHS  (auto-discovery; no reorganization required)
# ============================================================================

@dataclass
class Paths:
    base: str = "/media/data2/Sparse_SleepFM"
    stanford_psg: Optional[str] = None
    stanford_omop: Optional[str] = None
    dreem: Optional[str] = None
    michigan: Optional[str] = None
    shhs: Optional[str] = None
    mesa: Optional[str] = None
    mros: Optional[str] = None

    # candidate relative locations tried under `base` when override is None
    CANDS = {
        "stanford_psg": ["Labels/PSG/bids", "RAW/Stanford/PSG", "Labels/PSG",
                         "Stanford/PSG", "PSG/bids", "bids"],
        "stanford_omop": ["RAW/Stanford/OMOP", "Labels/OMOP-export",
                          "OMOP-export", "Labels/OMOP", "OMOP"],
        "dreem": ["Dreem", "RAW/Dreem", "RAW/DOD-H", "DOD-H", "Dreem/DODH"],
        "michigan": ["RAW/Michigan", "Michigan", "motion-and-heart-rate",
                     "Labels/Michigan", "apple_watch", "Walch"],
        "shhs": ["RAW/SHHS", "SHHS", "shhs", "RAW/shhs"],
        "mesa": ["RAW/MESA", "MESA", "mesa", "RAW/mesa"],
        "mros": ["RAW/MrOS", "MrOS", "mros", "RAW/MROS", "RAW/mros"],
    }

    def resolve(self, key: str) -> Optional[Path]:
        override = getattr(self, key)
        if override:
            p = Path(override)
            return p if p.exists() else None
        for c in self.CANDS[key]:
            p = Path(self.base) / c
            if p.exists():
                return p
        return None

    def resolved(self) -> Dict[str, Optional[Path]]:
        return {k: self.resolve(k) for k in self.CANDS}


# ============================================================================
# 2. CONFIG
# ============================================================================

@dataclass
class Config:
    paths: Paths = field(default_factory=Paths)
    out_dir: str = "runs/default"

    smoke: bool = False
    stage: str = "all"
    resume: Optional[str] = None         # explicit checkpoint path to load before training
    auto_resume: bool = True             # skip finished stages / resume mid-stage from out_dir
    force_pretrain: bool = False         # redo Stage 1 even if pretrained.pt exists
    ckpt_every: int = 1                  # save a numbered finetune snapshot every N epochs
    keep_last: int = 3                   # how many numbered snapshots to retain (0 = all)
    test_ckpt: str = "best"              # which checkpoint to evaluate on test: best|last
    seed: int = 1337
    device: str = "auto"
    num_workers: int = 4

    window_seconds: int = 300
    token_seconds: int = 5
    tokens_per_window: int = field(init=False)
    # sliding windows across the whole recording (more training data)
    sliding_windows: bool = True
    window_stride_seconds: int = 300        # = window_seconds -> non-overlapping
    max_windows_per_record: int = 12        # cap windows per night (bound dataset size)
    log_every: int = 50                     # progress log cadence (batches)

    embed_dim: int = 128
    n_latents: int = 64
    n_heads: int = 8
    n_passes: int = 3
    token_transformer: bool = False          # per-hub Transformer over tokens (helps AHI/events)
    token_tf_layers: int = 2
    share_pass_weights: bool = True
    res_blocks: int = 2
    ffn_mult: int = 2
    dropout: float = 0.1

    pre_epochs: int = 5
    fine_epochs: int = 10
    batch_size: int = 16        # raise via --batch_size 64/128 on large-VRAM GPUs
    lr: float = 3e-4
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    mask_ratio: float = 0.4
    modality_dropout: float = 0.3
    w_ahi: float = 1.0
    w_age: float = 0.5
    w_event: float = 1.0
    w_disease: float = 1.0
    min_disease_events: int = 10            # skip a disease C-index if fewer test events

    bootstrap: int = 1000
    max_per_dataset: Optional[int] = None
    # window cache (decode each recording once -> tiny npz; huge HDD speedup)
    use_cache: bool = True
    cache_dir: Optional[str] = None         # default: <base>/PROCESSED/so1_cache

    hub_specs: Dict[str, Dict[str, int]] = field(default_factory=dict)

    def __post_init__(self):
        self.tokens_per_window = self.window_seconds // self.token_seconds
        if not self.hub_specs:
            self.hub_specs = {k: dict(v) for k, v in HUB_BASE.items()}

    def samples_per_token(self, hub: str) -> int:
        return int(round(self.hub_specs[hub]["fs"] * self.token_seconds))

    def apply_smoke(self):
        self.smoke = True
        self.window_seconds = 60
        self.token_seconds = 5
        self.embed_dim = 32
        self.n_latents = 8
        self.n_heads = 4
        self.n_passes = 2
        self.res_blocks = 1
        self.pre_epochs = 1
        self.fine_epochs = 1
        self.batch_size = 4
        self.bootstrap = 50
        self.max_per_dataset = 24
        self.sliding_windows = False
        self.max_windows_per_record = 1
        self.num_workers = 0
        self.log_every = 10
        self.use_cache = False
        self.__post_init__()
        self.hub_specs = {
            "brain":         dict(channels=4, fs=20),
            "cardiac":       dict(channels=1, fs=20),
            "respiratory":   dict(channels=2, fs=5),
            "neuromuscular": dict(channels=3, fs=5),
        }
        if self.out_dir == "runs/default":
            self.out_dir = "runs/smoke"


# ============================================================================
# 3. UTILITIES
# ============================================================================

def set_seed(seed: int):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def pick_device(pref: str) -> torch.device:
    if pref == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def setup_logging(out_dir: str):
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout),
                  logging.FileHandler(Path(out_dir) / "run.log")])


