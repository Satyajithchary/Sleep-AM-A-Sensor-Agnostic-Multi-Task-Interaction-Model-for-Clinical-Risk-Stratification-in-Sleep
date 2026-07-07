"""
Cohort-specific label / annotation parsing.

Turns each cohort's native export (Stanford OMOP CSV parts, SHHS/NSRR
outcome CSVs, MESA/MrOS harmonized CSVs, CAISR respiratory-event CSVs, NSRR
scored-event XML) into one of two shapes consumed by `datasets.py`:
  * a `{patient_id: {label_dict}}` "store" for per-recording labels
    (AHI, age, disease onset/censoring, survival), or
  * a per-window event-interval helper for respiratory event labels.
"""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Dict, Optional

import numpy as np

from .config import LOG, DISEASES, N_DISEASES, ICD10_PREFIXES, NAME_KEYWORDS, pd
from .signal_utils import find_col, read_concat_csv, to_days, digits, norm_id

def find_dataset_csv(subdirs, patterns, exclude=None):
    """Search candidate directories for the first CSV matching patterns.
    `exclude` = substrings; any path containing one is skipped (e.g. 'Actigraphy')."""
    exclude = exclude or []
    for d in subdirs:
        d = Path(d)
        if not d.exists():
            continue
        for pat in patterns:
            for hit in sorted(d.glob("**/" + pat)):
                if not any(x.lower() in str(hit).lower() for x in exclude):
                    return hit
    return None


def parse_caisr_raw(csv_path, duration_sec=None, epoch_seconds=30):
    """Stanford BIDS sub-*_caisr_annotations.csv -> (ahi, per_epoch_events).

    The file is per-SAMPLE (~200 Hz, millions of rows). We detect the samples-per-
    epoch directly from the data (GCD of stage_caisr run-lengths, since staging is
    piecewise-constant per 30 s epoch), so the collapse does NOT depend on reading
    the EDF duration. We then:
      - count respiratory-event onsets on the raw resp_caisr column (0=none),
      - store ONE int8 flag per 30 s epoch for the token-level head,
      - compute AHI over SLEEP time (exclude unscored caisr_prob_*==9.0 and wake
        = argmax of the five stage probabilities)."""
    if pd is None:
        return None, None
    try:
        want = ["resp_caisr", "stage_caisr", "caisr_prob_n3", "caisr_prob_n2",
                "caisr_prob_n1", "caisr_prob_r", "caisr_prob_w"]
        head = pd.read_csv(csv_path, nrows=1)
        cols = [c for c in want if c in head.columns]
        rc = find_col(head.columns, ["resp_caisr", "resp", "respiration"])
        if rc is None:
            return None, None
        if rc not in cols:
            cols.append(rc)
        df = pd.read_csv(csv_path, usecols=cols, low_memory=False)
        resp = pd.to_numeric(df[rc], errors="coerce").fillna(0).to_numpy()
        N = len(resp)
        if N == 0:
            return None, None
        nz = resp != 0
        n_events = int((nz[1:] & ~nz[:-1]).sum() + (1 if nz[0] else 0))
        # --- samples per epoch from stage run-lengths (GCD) ---
        spe = None
        sc = find_col(df.columns, ["stage_caisr", "stage"])
        if sc is not None:
            st = pd.to_numeric(df[sc], errors="coerce").fillna(-1).to_numpy()
            bnd = np.flatnonzero(np.diff(st) != 0) + 1
            runs = np.diff(np.concatenate([[0], bnd, [N]]))
            if len(runs):
                spe = int(np.gcd.reduce(runs.astype(np.int64)))
        if not spe or spe < 900 or spe > 20000:            # implausible -> fallbacks
            if duration_sec and duration_sec > 0:
                spe = max(1, int(round(N / (duration_sec / epoch_seconds))))
            else:
                spe = 6000                                 # assume 200 Hz * 30 s
        n_ep = max(1, N // spe)
        # --- per-epoch event flag ---
        ep_idx = (np.arange(N) // spe).clip(0, n_ep - 1)
        per = np.zeros(n_ep, np.int8)
        if nz.any():
            np.maximum.at(per, ep_idx[nz], 1)
        # --- sleep-time denominator via stage-probability columns ---
        pcols = [find_col(df.columns, [f"caisr_prob_{s}"]) for s in ("n3", "n2", "n1", "r", "w")]
        sleep_hours = None
        if all(pcols):
            rep = (np.arange(n_ep) * spe + spe // 2).clip(0, N - 1)
            P = np.stack([pd.to_numeric(df[c], errors="coerce").to_numpy()[rep] for c in pcols], 1)
            scored = (P < 8).all(1)                         # 9.0 sentinel = unscored
            wake = P.argmax(1) == 4                          # index 4 == 'w'
            sleep_ep = scored & ~wake
            if sleep_ep.sum() > 0:
                sleep_hours = float(sleep_ep.sum()) * epoch_seconds / 3600.0
        if sleep_hours is None:
            sleep_hours = max(n_ep * epoch_seconds / 3600.0, 1e-6)
        return float(n_events / max(sleep_hours, 1e-6)), per
    except Exception:
        return None, None


def caisr_events_for_window(resp, start_sec, cfg, epoch_seconds=30):
    """Per-token event labels (0 none, 1 event) for the window at start_sec."""
    T = cfg.tokens_per_window
    ev = np.zeros(T, np.int64)
    for t in range(T):
        ep = (int(start_sec) + t * cfg.token_seconds) // epoch_seconds
        if 0 <= ep < len(resp):
            ev[t] = 1 if resp[ep] != 0 else 0
    return ev


def load_bdsp_master(base: Path):
    """Find bdsp_psg_master*.csv (links BIDS folder -> age/sex/patient id).
    Returns (subj2age, subj2person), keyed by several normalized id forms so the
    BIDS subject parsed from the EDF path can be matched regardless of prefix."""
    subj2age, subj2person = {}, {}
    if pd is None:
        return subj2age, subj2person
    cands = list(Path(base).glob("**/bdsp_psg_master*.csv"))
    if not cands:
        LOG.warning("[Stanford] no bdsp_psg_master*.csv found -> no age/OMOP link")
        return subj2age, subj2person
    try:
        df = pd.read_csv(cands[0], low_memory=False)
        fol = find_col(df.columns, ["BidsFolder", "bids_folder", "folder", "SessionID", "subject"])
        agec = find_col(df.columns, ["AgeAtVisit", "age", "age_at_visit"])
        pidc = find_col(df.columns, ["BDSPPatientID", "patient_id", "person_id"])
        LOG.info("[Stanford] bdsp master: %s | folder=%s age=%s pid=%s",
                 cands[0].name, fol, agec, pidc)
        if fol is None:
            return subj2age, subj2person

        def forms_for(val):
            s = str(val)
            base_ = os.path.basename(s.rstrip("/"))
            ks = {norm_id(s), norm_id(base_), norm_id(s.replace("sub-", "")),
                  norm_id(base_.replace("sub-", ""))}
            d = digits(s)
            if d:
                ks.add("d" + d)
            return {k for k in ks if k}
        for ridx in df.index:
            age = None
            if agec and df.at[ridx, agec] == df.at[ridx, agec]:
                try:
                    age = float(df.at[ridx, agec])
                except Exception:
                    age = None
            person = str(df.at[ridx, pidc]) if (pidc and df.at[ridx, pidc] == df.at[ridx, pidc]) else None
            for k in forms_for(df.at[ridx, fol]):
                if age is not None:
                    subj2age[k] = age
                if person is not None:
                    subj2person[k] = person
        LOG.info("[Stanford] bdsp master rows=%d -> %d age keys, %d person keys",
                 len(df), len(subj2age), len(subj2person))
    except Exception as e:
        LOG.warning("[Stanford] bdsp master read failed (%s)", e)
    return subj2age, subj2person


def build_stanford_omop_store(omop_dir: Path, cfg=None) -> Dict[str, dict]:
    """Stanford OMOP labels, keyed by person_id (str).
    Always builds age + all-cause mortality from the demographics MV (death_date).
    Augments with the other 9 diseases IF a usable diagnosis/condition table is
    found (master_diagnostics.csv or cohort_export_mv_condition_search_*).
    Diseases mapped via ICD-10 prefix or diagnosis-name keyword.
    >>> CONFIRM the detected column names printed in the log."""
    out: Dict[str, dict] = {}
    if pd is None:
        LOG.warning("[OMOP] pandas missing -> no Stanford EHR labels"); return out

    # ---------- demographics: age + mortality (death_date) ----------
    demo_files = sorted({*omop_dir.glob("*master_demograph*"), *omop_dir.glob("*demograph*"),
                         *omop_dir.glob("*person*")})
    ref_year = 2015  # >>> CONFIRM approximate study/baseline year if no study date
    if demo_files:
        demo = read_concat_csv(demo_files)
        if demo is not None and not demo.empty:
            LOG.info("[OMOP] demographics: %d rows, cols=%s", len(demo), list(demo.columns)[:14])
            dp = find_col(demo.columns, ["person_id", "patient_id", "subject_id", "mrn", "id"])
            ac = find_col(demo.columns, ["age", "age_at_study", "age_years"])
            yc = find_col(demo.columns, ["date_of_birth", "year_of_birth", "birth_year", "yob", "dob"])
            dc = find_col(demo.columns, ["death_date", "death_datetime", "date_of_death", "deathdate"])
            LOG.info("[OMOP] demo cols: pid=%s age=%s dob=%s death=%s", dp, ac, yc, dc)
            if dp is not None:
                dob = pd.to_datetime(demo[yc], errors="coerce") if yc else None
                dod = pd.to_datetime(demo[dc], errors="coerce") if dc else None
                for ridx in demo.index:
                    spid = str(demo.at[ridx, dp])
                    lab = out.get(spid, {"surv_time": np.full(N_DISEASES, np.nan, np.float32),
                                         "surv_event": np.zeros(N_DISEASES, np.float32),
                                         "surv_mask": np.zeros(N_DISEASES, np.float32)})
                    # age
                    if ac and demo.at[ridx, ac] == demo.at[ridx, ac]:
                        try:
                            lab["age"] = float(demo.at[ridx, ac])
                        except Exception:
                            pass
                    elif dob is not None and pd.notna(dob.iloc[ridx]):
                        lab["age"] = float(ref_year - dob.iloc[ridx].year)
                    # mortality: study date approx = dob + age years; else fixed baseline
                    di = DISEASES.index("all_cause_mortality")
                    study = None
                    if dob is not None and pd.notna(dob.iloc[ridx]) and "age" in lab:
                        study = dob.iloc[ridx] + pd.to_timedelta(lab["age"] * 365.25, unit="D")
                    if dod is not None and pd.notna(dod.iloc[ridx]):
                        t = (dod.iloc[ridx] - study).days if study is not None else 365.0 * 5
                        lab["surv_time"][di] = max(float(t), 1.0); lab["surv_event"][di] = 1.0
                    else:
                        lab["surv_time"][di] = 365.0 * 8  # censored (>>> set true last-contact if available)
                        lab["surv_event"][di] = 0.0
                    lab["surv_mask"][di] = 1.0
                    out[spid] = lab

    # ---------- diagnoses: the other 9 diseases (optional) ----------
    # diagnosis/condition table: PREFER condition_search (real ICD conditions).
    # The cohort_export_mv_diagnostic_cohort_* files are NOTES/encounters, NOT
    # diagnoses, so they are explicitly excluded.
    search_dirs = [omop_dir]
    if cfg is not None:
        le = Path(cfg.paths.base) / "Labels" / "OMOP-export"
        if le.exists() and le != omop_dir:
            search_dirs.append(le)
    diag_files = []
    for d in search_dirs:
        diag_files += list(d.glob("*condition_search*"))
    if not diag_files:  # fall back to a master_diagnostics if no condition_search
        for d in search_dirs:
            diag_files += list(d.glob("*master_diagnos*"))
    diag_files = sorted({f for f in diag_files
                         if "demograph" not in f.name.lower()
                         and "diagnostic_cohort" not in f.name.lower()})
    if not diag_files:
        LOG.warning("[OMOP] no condition_search/diagnosis table found -> age + mortality only")
        _finalize_omop(out); return out
    LOG.info("[OMOP] diagnosis source: %d file(s), e.g. %s",
             len(diag_files), diag_files[0].name)
    diag = read_concat_csv(diag_files)
    if diag is None or diag.empty:
        _finalize_omop(out); return out
    LOG.info("[OMOP] diagnoses: %d rows from %d file(s), cols=%s",
             len(diag), len(diag_files), list(diag.columns)[:20])

    pid_c = find_col(diag.columns, ["person_id", "patient_id", "subject_id", "mrn", "pid", "person", "id"])
    date_c = find_col(diag.columns, ["condition_start_date", "diagnosis_date", "start_date",
                                     "onset_date", "condition_date", "date", "diag_date"])
    code_c = find_col(diag.columns, ["icd10", "icd", "condition_source_value", "source_value",
                                     "concept_code", "code"])
    name_c = find_col(diag.columns, ["concept_name", "condition_name", "diagnosis_name",
                                     "description", "diagnosis", "condition", "name"])
    LOG.info("[OMOP] diagnosis cols: pid=%s date=%s code=%s name=%s", pid_c, date_c, code_c, name_c)
    if pid_c is None or (code_c is None and name_c is None):
        LOG.warning("[OMOP] diagnosis table lacks pid/code/name -> age + mortality only "
                    "(give me the header of this file and I will map it)")
        _finalize_omop(out); return out

    dser = to_days(diag[date_c]) if date_c else None
    is_dt = dser is not None and np.issubdtype(getattr(dser, "dtype", np.dtype("O")), np.datetime64)

    def row_diseases(code, name):
        res = set()
        c = re.sub(r"[^A-Z0-9]", "", str(code).upper()) if (code is not None and code == code) else ""
        n = str(name).lower() if (name is not None and name == name) else ""
        for di, dis in enumerate(DISEASES):
            if dis == "all_cause_mortality":
                continue
            if c and any(c.startswith(p) for p in ICD10_PREFIXES.get(dis, [])):
                res.add(di)
            if n and any(kw in n for kw in NAME_KEYWORDS.get(dis, [])):
                res.add(di)
        return res

    grp = diag.groupby(pid_c)
    ref = {}
    if is_dt:
        for pid, idx in grp.groups.items():
            ref[str(pid)] = dser.loc[idx].min()
    matched = 0
    for pid, sub in grp:
        spid = str(pid)
        lab = out.get(spid, {"surv_time": np.full(N_DISEASES, np.nan, np.float32),
                             "surv_event": np.zeros(N_DISEASES, np.float32),
                             "surv_mask": np.zeros(N_DISEASES, np.float32)})
        r0 = ref.get(spid); max_day = 0.0
        for ridx in sub.index:
            dis = row_diseases(diag.at[ridx, code_c] if code_c else None,
                               diag.at[ridx, name_c] if name_c else None)
            if not dis:
                continue
            matched += 1
            if is_dt and r0 is not None:
                day = max((dser.loc[ridx] - r0).days, 1.0)
            elif dser is not None and not is_dt and dser.loc[ridx] == dser.loc[ridx]:
                day = max(float(dser.loc[ridx]), 1.0)
            else:
                day = 1.0
            max_day = max(max_day, day)
            for di in dis:
                if np.isnan(lab["surv_time"][di]) or day < lab["surv_time"][di] or lab["surv_event"][di] == 0:
                    lab["surv_time"][di] = day; lab["surv_event"][di] = 1.0
                lab["surv_mask"][di] = 1.0
        # diseases ascertained by this EHR but not diagnosed -> censored
        censor = max(max_day, 365.0 * 5)
        for di in range(N_DISEASES):
            if DISEASES[di] == "all_cause_mortality":
                continue
            lab["surv_mask"][di] = 1.0
            if np.isnan(lab["surv_time"][di]):
                lab["surv_time"][di] = censor; lab["surv_event"][di] = 0.0
        out[spid] = lab
    LOG.info("[OMOP] %d diagnosis rows mapped to target diseases across %d persons",
             matched, len(out))
    _finalize_omop(out)
    return out


def _finalize_omop(out):
    """Replace any remaining NaN survival times with a censored default."""
    for lab in out.values():
        st = lab.get("surv_time")
        if st is None:
            continue
        for di in range(N_DISEASES):
            if np.isnan(st[di]):
                st[di] = 365.0 * 5


def build_shhs_store(csv_path: Path) -> Dict[str, dict]:
    """SHHS CVD-summary -> survival. Uses censdate (follow-up days) as the time
    for every incident event (the summary has flags, not per-event dates).
    Maps: mortality(vital), stroke, MI, CHF, AFib where columns exist.
    >>> CONFIRM `vital` coding -- the death-rate is logged so you can verify."""
    out: Dict[str, dict] = {}
    if pd is None:
        return out
    try:
        df = pd.read_csv(csv_path, low_memory=False)
    except Exception as e:
        LOG.warning("[SHHS] read failed (%s)", e); return out
    cols = df.columns
    idc = find_col(cols, ["nsrrid", "pptid", "id"])
    LOG.info("[SHHS] outcomes cols sample=%s ; id=%s", list(cols)[:30], idc)
    if idc is None:
        return out

    cens_c = find_col(cols, ["censdate", "cens_date", "fu_days", "followup_days", "censtime"])
    vital_c = find_col(cols, ["vital", "any_death", "died", "death"])
    # disease -> incident flag column (time comes from censdate for all)
    flag = {
        "stroke": find_col(cols, ["stroke", "incident_stroke"]),
        "myocardial_infarction": find_col(cols, ["mi", "incident_mi"]),
        "congestive_heart_failure": find_col(cols, ["chf", "incident_chf", "hf"]),
        "atrial_fibrillation": find_col(cols, ["afibincident", "afib", "afib_incident"]),
    }
    age_c = find_col(cols, ["age_s1", "age", "ageyear"])
    LOG.info("[SHHS] mapped cols: cens=%s vital=%s %s age=%s", cens_c, vital_c,
             {k: v for k, v in flag.items() if v}, age_c)

    def num(v):
        try:
            return float(v)
        except Exception:
            return np.nan

    n_death = 0
    for ridx in df.index:
        pid = str(df.at[ridx, idc]); d = digits(pid) or pid
        st = np.full(N_DISEASES, np.nan, np.float32)
        se = np.zeros(N_DISEASES, np.float32); sm = np.zeros(N_DISEASES, np.float32)
        cens = num(df.at[ridx, cens_c]) if cens_c else np.nan
        time = cens if (cens == cens and cens > 0) else 1825.0
        # mortality
        di = DISEASES.index("all_cause_mortality")
        if vital_c is not None:
            v = num(df.at[ridx, vital_c])
            dead = (v == 0) if vital_c == "vital" else (v == 1)  # >>> CONFIRM
            st[di], se[di], sm[di] = time, (1.0 if dead else 0.0), 1.0
            n_death += int(dead)
        # incident diseases
        for dis, fc in flag.items():
            if fc is None:
                continue
            di = DISEASES.index(dis); ev = num(df.at[ridx, fc])
            if np.isnan(ev):
                continue
            sm[di] = 1.0; st[di] = time; se[di] = 1.0 if ev >= 1 else 0.0
        lab = {"surv_time": np.nan_to_num(st, nan=time), "surv_event": se, "surv_mask": sm}
        if age_c:
            a = num(df.at[ridx, age_c])
            if not np.isnan(a):
                lab["age"] = a
        out[d] = lab
    LOG.info("[SHHS] built outcomes for %d subjects | deaths=%d (%.1f%%) "
             "-- if this %% looks inverted, flip the `vital` coding",
             len(out), n_death, 100.0 * n_death / max(len(out), 1))
    return out


def build_tabular_store(csv_path: Path, dataset: str) -> Dict[str, dict]:
    """MESA / MrOS: pull AHI + age (+ id). >>> CONFIRM AHI/age column names."""
    out: Dict[str, dict] = {}
    if pd is None:
        return out
    try:
        df = pd.read_csv(csv_path, low_memory=False)
    except Exception as e:
        LOG.warning("[%s] read failed (%s)", dataset, e); return out
    cols = df.columns
    idc = find_col(cols, ["mesaid", "nsrrid", "id", "pptid"])
    ahic = find_col(cols, ["nsrr_ahi_hp3r_aasm15", "ahi_a0h3a", "ahi_a0h3", "ahi_a0h4a",
                           "ahi_a0h4", "nsrr_ahi", "poahi", "oahi", "rdi", "ahi"])
    agec = find_col(cols, ["nsrr_age", "sleepage5c", "vsage1", "age5c", "age", "ageyear"])
    LOG.info("[%s] tabular columns: id=%s ahi=%s age=%s", dataset, idc, ahic, agec)
    if idc is None:
        return out
    for ridx in df.index:
        pid = str(df.at[ridx, idc]); d = digits(pid) or pid
        lab = {}
        if ahic:
            try:
                a = float(df.at[ridx, ahic])
                if a == a:
                    lab["ahi"] = a
            except Exception:
                pass
        if agec:
            try:
                g = float(df.at[ridx, agec])
                if g == g:
                    lab["age"] = g
            except Exception:
                pass
        if lab:
            out[d] = lab
    LOG.info("[%s] built tabular labels for %d subjects", dataset, len(out))
    return out


def parse_ahi_from_xml(xml_path: Path) -> Optional[float]:
    """NSRR-style annotation XML: count apnea+hypopnea ScoredEvents / total hours."""
    try:
        import xml.etree.ElementTree as ET
        root = ET.parse(xml_path).getroot()
        n_events, max_dur = 0, 0.0
        for el in root.iter():
            tag = el.tag.lower(); txt = (el.text or "").lower()
            if ("eventconcept" in tag or "name" in tag or "type" in tag):
                if "apnea" in txt or "hypopnea" in txt:
                    n_events += 1
            if "duration" in tag:
                try:
                    max_dur = max(max_dur, float(el.text))
                except Exception:
                    pass
        if max_dur <= 0:
            return None
        return float(n_events / (max_dur / 3600.0))
    except Exception:
        return None


_NSRR_EV_CACHE: Dict[str, list] = {}


def parse_nsrr_event_intervals(xml_path):
    """NSRR XML -> list of (start_sec, end_sec) respiratory-event intervals (cached).
    Looks for ScoredEvent nodes whose concept mentions apnea/hypopnea, reading the
    sibling Start + Duration values."""
    key = str(xml_path)
    if key in _NSRR_EV_CACHE:
        return _NSRR_EV_CACHE[key]
    intervals = []
    try:
        import xml.etree.ElementTree as ET
        root = ET.parse(xml_path).getroot()
        for ev in root.iter():
            if not ev.tag.lower().endswith("scoredevent"):
                continue
            concept = start = dur = None
            for ch in ev:
                t = ch.tag.lower()
                if "eventconcept" in t or t.endswith("name") or t.endswith("type"):
                    concept = (ch.text or "").lower()
                elif t.endswith("start"):
                    start = ch.text
                elif "duration" in t:
                    dur = ch.text
            if concept and ("apnea" in concept or "hypopnea" in concept):
                try:
                    s = float(start); d = float(dur)
                    intervals.append((s, s + d))
                except Exception:
                    pass
    except Exception:
        intervals = []
    _NSRR_EV_CACHE[key] = intervals
    return intervals


def nsrr_events_for_window(intervals, start_sec, cfg):
    """Per-token event labels (1 if the token's time overlaps an event)."""
    T = cfg.tokens_per_window
    ev = np.zeros(T, np.int64)
    if not intervals:
        return ev
    for t in range(T):
        t0 = float(start_sec) + t * cfg.token_seconds
        t1 = t0 + cfg.token_seconds
        for (s, e) in intervals:
            if s < t1 and e > t0:
                ev[t] = 1
                break
    return ev


# ============================================================================
# 7. MODEL  (unchanged core)
# ============================================================================

