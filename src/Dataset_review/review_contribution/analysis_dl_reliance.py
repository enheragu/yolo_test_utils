from __future__ import annotations

"""
Collect modality-ablation validations into a composition coordinate for
architectural (deep-learning) fusion methods.

``latent_z`` places image-level fusion methods on the visible↔thermal axis by
measuring the fused image.  ``early_4ch`` / ``middle_4ch`` / ``late_4ch`` /
``split_late_4ch`` have no fused image — the fusion happens inside the
network — so their composition coordinate must be *behavioral*: how much does
the trained detector rely on each modality?

Protocol (see ``--ablate`` in argument_parser / enqueue_reval):
  1. Validate each trained model normally (the ``npzfix`` reval, or training
     results) → mAP_full.
  2. Validate with the thermal channel replaced by its per-image mean
     (``--ablate thermal --tag ablate_th``) → mAP_no_th.
  3. Same for visible (``--ablate visible --tag ablate_vis``) → mAP_no_vis.

Thermal reliance per run:

    Δ_th  = max(mAP_full − mAP_no_th, 0)     # damage caused by losing thermal
    Δ_vis = max(mAP_full − mAP_no_vis, 0)
    ρ     = Δ_th / (Δ_th + Δ_vis)  ∈ [0, 1]

ρ is the behavioral analog of ``latent_z`` (0 = relies only on visible,
1 = only on thermal) and is what ``analysis_anchor_model --reliance-csv``
consumes to place these methods on the composition axis.  It is not the same
measurement as latent_z (input content vs learned reliance) — rows carry
``z_source = ablation`` so downstream plots can mark them.

This module is a pure filesystem scan (no GPU): run it after the ablation
val jobs have gone through the queue.
"""

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

_SRC_DIR = Path(__file__).resolve().parents[2]
if str(_SRC_DIR) not in sys.path:
    sys.path.append(str(_SRC_DIR))

from Dataset.constants import kaist_path  # noqa: E402  (runs/detect lives here)

DETECT_BASE = Path(kaist_path) / "runs" / "detect"
_DEFAULT_REPORTS = Path.home() / ".cache" / "eeha_review_fusion_contribution" / "reports"
_GROUP_RE = re.compile(r"^variance_(kaist|llvip)_(.+?)(?:_(day|night))?$")

BASELINE_TAGS = ("npzfix",)          # preferred apples-to-apples baseline
ABLATE_TH_TAG = "ablate_th"
ABLATE_VIS_TAG = "ablate_vis"


def _val_map(results_yaml: Path, metric: str = "mAP50-95",
             target_class: str = "person") -> float | None:
    try:
        data = yaml.safe_load(open(results_yaml)) or {}
    except Exception as exc:  # unreadable/corrupt yaml — skip, don't crash the scan
        print(f"[dl_reliance] unreadable {results_yaml}: {exc}", file=sys.stderr)
        return None
    for key in sorted(k for k in data if str(k).startswith("validation")):
        cls = (data[key].get("data") or {}).get(target_class)
        if isinstance(cls, dict) and metric in cls:
            return float(cls[metric])
    return None


def _tag_map(rep: Path, tag: str, metric: str) -> float | None:
    """mAP from the newest results.yaml under <rep>/<tag>/*/."""
    candidates = sorted(rep.glob(f"{tag}/*/results.yaml"))
    for res in reversed(candidates):
        val = _val_map(res, metric)
        if val is not None:
            return val
    return None


def collect(equalization: str, metric: str) -> pd.DataFrame:
    rows = []
    eq_dir = DETECT_BASE / equalization
    if not eq_dir.is_dir():
        print(f"[dl_reliance] no such group dir: {eq_dir}", file=sys.stderr)
        return pd.DataFrame()
    for group in sorted(eq_dir.iterdir()):
        m = _GROUP_RE.match(group.name)
        if not m or not group.is_dir():
            continue
        dataset, method, cond = m.group(1), m.group(2), m.group(3)
        condition = cond or ("night" if dataset == "llvip" else None)
        for rep in sorted(p for p in group.iterdir() if p.is_dir()):
            no_th = _tag_map(rep, ABLATE_TH_TAG, metric)
            no_vis = _tag_map(rep, ABLATE_VIS_TAG, metric)
            if no_th is None and no_vis is None:
                continue  # rep without ablation runs — nothing to collect
            full = None
            for tag in BASELINE_TAGS:
                full = _tag_map(rep, tag, metric)
                if full is not None:
                    break
            if full is None:
                full = _val_map(rep / "results.yaml", metric)
            if None in (full, no_th, no_vis):
                print(f"[dl_reliance] incomplete triplet in {rep} "
                      f"(full={full}, no_th={no_th}, no_vis={no_vis})",
                      file=sys.stderr)
                continue
            d_th = max(full - no_th, 0.0)
            d_vis = max(full - no_vis, 0.0)
            rho = d_th / (d_th + d_vis) if (d_th + d_vis) > 0 else float("nan")
            rows.append({
                "dataset": dataset, "condition": condition, "method": method,
                "run": rep.name, "map_full": full,
                "map_no_th": no_th, "map_no_vis": no_vis,
                "delta_th": d_th, "delta_vis": d_vis, "thermal_reliance": rho,
            })
    return pd.DataFrame(rows)


def aggregate(runs: pd.DataFrame) -> pd.DataFrame:
    if runs.empty:
        return runs
    agg = (runs.dropna(subset=["thermal_reliance"])
               .groupby(["dataset", "condition", "method"])
               .agg(thermal_reliance=("thermal_reliance", "mean"),
                    thermal_reliance_std=("thermal_reliance", "std"),
                    n_runs=("thermal_reliance", "size"),
                    map_full_mean=("map_full", "mean"),
                    map_no_th_mean=("map_no_th", "mean"),
                    map_no_vis_mean=("map_no_vis", "mean"))
               .reset_index())
    agg["z_source"] = "ablation"
    return agg


def main() -> int:
    p = argparse.ArgumentParser(
        description="Collect modality-ablation vals into a behavioral "
                    "composition coordinate (thermal reliance) per method.")
    p.add_argument("--equalization", default="no_equalization",
                   choices=["no_equalization", "rgb_equalization",
                            "th_equalization", "rgb_th_equalization"])
    p.add_argument("--metric", default="mAP50-95",
                   choices=["P", "R", "mAP50", "mAP50-95"])
    p.add_argument("--report-dir", default=None,
                   help="Output dir (default: <reports>/dl_reliance).")
    args = p.parse_args()

    report_dir = (Path(args.report_dir) if args.report_dir
                  else _DEFAULT_REPORTS / "dl_reliance")
    report_dir.mkdir(parents=True, exist_ok=True)

    runs = collect(args.equalization, args.metric)
    if runs.empty:
        print("[dl_reliance] no ablation runs found yet — enqueue them with "
              "scripts/enqueue_reval.py --ablate thermal --tag ablate_th (and "
              "--ablate visible --tag ablate_vis), let the queue drain, rerun.")
        return 0

    out_runs = report_dir / f"dl_reliance_runs_{args.equalization}.csv"
    out_agg = report_dir / f"dl_reliance_{args.equalization}.csv"
    runs.to_csv(out_runs, index=False, float_format="%.6g")
    agg = aggregate(runs)
    agg.to_csv(out_agg, index=False, float_format="%.6g")
    print(f"[dl_reliance] {len(runs)} runs, {len(agg)} method-slices")
    print(f"[dl_reliance] per-run -> {out_runs}")
    print(f"[dl_reliance] summary -> {out_agg}   (feed to "
          f"analysis_anchor_model --reliance-csv)")
    with pd.option_context("display.width", 140):
        print(agg.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
