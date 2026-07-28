from __future__ import annotations

"""
Parse training results CSV and correlate them with computed latent_z.

Encapsulates CSV parsing so that changes in column naming or format only
require editing this module.  Produces per-method training-metric statistics
keyed by (fusion_type, condition, equalization) that the pipeline can overlay
on latent_z for correspondence analysis.
"""

import re
from pathlib import Path
import numpy as np
import pandas as pd


DEFAULT_CSV_PATH = Path(__file__).parent / "raw_data" / "raw_training_data.csv"

# Training metrics we track (matches CSV column names).
TRAINING_METRICS = ["P", "R", "mAP50", "mAP50-95"]

# The CSV ``Type`` column collapses method variants into a shared tag
# (wavelet_max -> wavelet, ssim_v2 -> ssim, sobel_weighted -> sobel,
# early_4ch -> early, ...).  Filtering on ``Type`` therefore either pools
# distinct methods or, when queried with the full pipeline name, silently
# matches nothing.  The ``Label`` column keeps the full variance-group key
# (``... (variance_<ds>_<method>[_<cond>])``) whose method part matches the
# pipeline method names exactly — that is the join key to use.
_VARIANCE_TAG_RE = re.compile(r"variance_(kaist|llvip)_(.+?)(?:_(day|night))?\)")


def parse_method_tag(label: object) -> str | None:
    """Extract the full method tag from a Label's variance-group key.

    ``Day WAVELET (variance_kaist_wavelet_max_day)`` -> ``wavelet_max``.
    Returns ``None`` when the label does not carry a variance key.
    """
    m = _VARIANCE_TAG_RE.search(str(label))
    return m.group(2) if m else None


def load_training_results(
    csv_path: str | Path = DEFAULT_CSV_PATH,
    target_class: str = "person",
) -> pd.DataFrame:
    """Load training results CSV, filter to a target class, drop bad rows.

    Adds a ``method_tag`` column parsed from ``Label`` (falling back to
    ``Type`` for rows without a variance key); downstream slicing must use
    ``method_tag``, never ``Type`` (see ``_VARIANCE_TAG_RE`` note).

    Parameters
    ----------
    csv_path : str | Path
        Path to the raw CSV.  Defaults to raw_data/raw_training_data.csv.
    target_class : str
        Only keep rows for this class (default ``person``).
    """
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Training results CSV not found: {csv_path}")

    df = pd.read_csv(csv_path)
    df = df[df["Class"] == target_class].copy()
    # Drop rows with unknown equalization or unusable types
    df = df[df["Group Key"].isin(
        ["no_equalization", "rgb_equalization", "th_equalization", "rgb_th_equalization"])]
    df = df[df["Condition"].isin(["day", "night"])]
    tags = df["Label"].map(parse_method_tag)
    df["method_tag"] = tags.fillna(df["Type"])
    return df.reset_index(drop=True)


def get_runs(
    df: pd.DataFrame,
    fusion_type: str,
    condition: str,
    equalization: str,
    dataset: str,
) -> pd.DataFrame:
    """Return all runs matching ``(fusion_type, condition, equalization)``.

    ``fusion_type`` is matched against ``method_tag`` (exact), so variant
    methods (``wavelet`` vs ``wavelet_max``) never pool together.
    """
    filtered = df[
        (df["method_tag"] == fusion_type)
        & (df["Condition"] == condition)
        & (df["Group Key"] == equalization)
        & (df["Dataset"] == dataset)
    ]
    print(f"Filtering training results for method_tag={fusion_type}, condition={condition}, equalization={equalization}, dataset={dataset}. Found {len(filtered)} matching runs.")
    return filtered

def build_method_metrics(
    df: pd.DataFrame,
    method_name: str,
    condition: str,
    equalization: str,
    dataset: str,
) -> dict | None:
    """Summarise training metrics for one fusion method × condition × equalization.

    Returns a dict with per-metric ``values`` list (all runs) and ``mean``/``std``,
    or ``None`` if no matching runs were found.
    """
    csv_type = method_name
    runs = get_runs(df, csv_type, condition, equalization, dataset)
    if runs.empty:
        return None
    info = {"method_name": method_name, "csv_type": csv_type, "n_runs": len(runs),
            "metrics": {}}
    for metric in TRAINING_METRICS:
        vals = runs[metric].dropna().to_numpy(dtype=np.float64)
        if vals.size == 0:
            continue
        info["metrics"][metric] = {
            "values": vals,
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals)),
            "median": float(np.median(vals)),
        }
    return info


def build_dataset_metrics(
    df: pd.DataFrame,
    method_names: list[str],
    condition: str,
    equalization: str,
    dataset: str,
) -> dict[str, dict]:
    """Return a mapping ``{method_name -> metrics dict}`` for a given slice."""
    out = {}
    dataset_tag_csv = "llvip_80_20" if dataset == "llvip" else "kaist_80_20"
    for name in method_names:
        entry = build_method_metrics(df, name, condition, equalization, dataset_tag_csv)
        if entry is not None:
            out[name] = entry
    return out
