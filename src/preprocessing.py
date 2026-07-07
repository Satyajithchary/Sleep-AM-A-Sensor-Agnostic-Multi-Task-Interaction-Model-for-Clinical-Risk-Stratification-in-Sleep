"""
Folder auto-discovery diagnostics (`--inspect`): for each configured cohort
path, reports file counts by type and previews the first EDF/H5/CSV found so
a first-time run can confirm column names and channel-to-hub mapping before
committing to a full pass.
"""
from __future__ import annotations

from .config import Config, mne, h5py, pd, map_channel

def inspect_paths(cfg: Config):
    paths = cfg.paths
    print("\n" + "=" * 72)
    print("DATASET INSPECTION (base = %s)" % paths.base)
    print("=" * 72)
    for key, p in paths.resolved().items():
        print(f"\n[{key}] -> {p if p else 'NOT FOUND'}")
        if p is None:
            continue
        edfs = list(p.glob("**/*.edf")) + list(p.glob("**/*.EDF"))
        h5s = list(p.glob("**/*.h5")) + list(p.glob("**/*.hdf5"))
        csvs = sorted(set(list(p.glob("**/*.csv")) + list(p.glob("**/*csv_part*"))))
        txts = list(p.glob("**/*.txt"))
        print(f"   edf={len(edfs)}  h5={len(h5s)}  csv={len(csvs)}  txt={len(txts)}")
        if edfs and mne is not None:
            try:
                raw = mne.io.read_raw_edf(edfs[0], preload=False, verbose="ERROR")
                mapped = [(c, map_channel(c)) for c in raw.ch_names][:12]
                print(f"   first EDF: {edfs[0].name}  sfreq={raw.info['sfreq']:.0f}")
                print(f"     channels->hub: {mapped}")
            except Exception as e:
                print(f"   (could not read first EDF: {e})")
        if h5s and h5py is not None:
            try:
                keys = []
                with h5py.File(h5s[0], "r") as hf:
                    hf.visititems(lambda n, o: keys.append(n) if isinstance(o, h5py.Dataset) else None)
                print(f"   first h5: {h5s[0].name}  datasets={keys[:12]}")
            except Exception as e:
                print(f"   (could not read first h5: {e})")
        if csvs and pd is not None:
            try:
                df = pd.read_csv(csvs[0], nrows=3, low_memory=False)
                print(f"   first csv: {csvs[0].name}  cols={list(df.columns)[:15]}")
            except Exception as e:
                print(f"   (could not read first csv: {e})")
    print("\n" + "=" * 72)
    print("Tip: if a folder shows NOT FOUND, pass it explicitly, e.g.")
    print("  python main.py --michigan /path/to/walch --shhs /path/to/SHHS")
    print("=" * 72 + "\n")

