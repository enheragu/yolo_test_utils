from __future__ import annotations

"""
Anchor-interpolation model: is a fused method better than linearly mixing
the two modalities it sits between?

``latent_z`` is a *composition* axis (how much thermal the fused image
carries), not a quality axis: the sign of r(latent_z, mAP) per slice simply
follows which modality is informative there (day: visible wins -> negative;
night: lwir wins -> positive).  Correlating latent_z with mAP per slice is
therefore the wrong question.  The right baseline is the line joining the
two single-modality anchors:

    pred(method) = mAP(visible) + (mAP(lwir) - mAP(visible)) * t
    t            = (latent_z - latent_z_visible) / (latent_z_lwir - latent_z_visible)

The model has ZERO fitted parameters — both endpoints are measured.  The
per-method residual ``actual - pred`` is the quantity of interest:

    residual > 0  ->  the fusion extracts more than a linear trade-off of
                      modality shares would give ("synergy").
    residual < 0  ->  mixing costs more than proportional ("fusion cost").

Residuals are comparable across methods and across slices (they are already
anchored to each slice's own modality utility), which makes them the honest
cross-dataset "value of fusion" score that raw mAP or raw latent_z cannot be.

Outputs (under ``--report-dir``, default ``<reports>/anchor_model``):
  - ``anchor_model_data_<tag>.csv``     per (slice, method): latent_z, t,
                                        metric summary, prediction, residual.
  - ``anchor_model_summary_<tag>.csv``  per slice: anchors, u, r, RMSE, mean
                                        residual + pooled rows.
  - ``anchor_model_scatter_<tag>.png``  one panel per slice: runs, summaries,
                                        anchor line, residual segments.
  - ``anchor_model_residuals_<tag>.png``  cross-slice residual dot plot
                                        (the "synergy ranking").
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy import stats as sstats

_SRC_DIR = Path(__file__).resolve().parents[2]
if str(_SRC_DIR) not in sys.path:
    sys.path.append(str(_SRC_DIR))

from Dataset_review.review_contribution.training_results_check import (  # noqa: E402
    DEFAULT_CSV_PATH, load_training_results, build_dataset_metrics,
)
from Dataset_review.review_contribution.analysis_latent2d import (  # noqa: E402
    _load_overview, _parse_slices, _equalization_tag,
    _MARKER_MAP, _COLOR_MAP, _ANCHOR_METHODS, _DEFAULT_SLICES, _DEFAULT_REPORTS,
)


def _reduce(values: np.ndarray, reducer: str) -> float:
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return float("nan")
    if reducer == "mean":
        return float(values.mean())
    if reducer == "median":
        return float(np.median(values))
    if reducer == "p90":
        sigma = float(values.std(ddof=1)) if values.size > 1 else 0.0
        return float(values.mean()) + 1.28 * sigma
    raise ValueError(f"Unknown reducer: {reducer}")


# ---------------------------------------------------------------------------
# Core computation
# ---------------------------------------------------------------------------

def build_slice_frame(df_overview: pd.DataFrame,
                      dataset: str,
                      condition: str,
                      equalization: str,
                      metric: str,
                      reducer: str,
                      training_csv: Path,
                      reliance: pd.DataFrame | None = None,
                      ) -> tuple[pd.DataFrame, dict] | None:
    """Return (per-method rows, slice summary) or None when anchors missing.

    Methods present in the training CSV but absent from the overview
    (architectural fusion: ``early_4ch``, ``middle_4ch``, ... — no fused
    image, hence no latent_z) are still included: they get NaN on the
    composition axis but a valid ``gain_over_best_modality``, so the
    axis-free comparison covers every trained method.

    When ``reliance`` (from :mod:`analysis_dl_reliance`) is provided, methods
    without an image-based latent_z take their behavioral thermal-reliance ρ
    as composition coordinate instead (``z_source = ablation``): ρ shares the
    same anchoring (0 = visible-only, 1 = thermal-only) but measures learned
    reliance rather than image content — plots mark these methods with ``*``.
    """
    raw = load_training_results(training_csv)
    overview_names = list(df_overview["method"].astype(str))
    dataset_tag = "llvip_80_20" if dataset == "llvip" else "kaist_80_20"
    csv_names = sorted(raw[(raw["Dataset"] == dataset_tag)
                           & (raw["Condition"] == condition)
                           & (raw["Group Key"] == equalization)]["method_tag"].unique())
    method_names = list(dict.fromkeys(overview_names + csv_names))
    metrics = build_dataset_metrics(raw, method_names, condition, equalization, dataset)

    def _summary(name: str) -> tuple[float, float, int, np.ndarray]:
        entry = metrics.get(name)
        if entry is None or metric not in entry["metrics"]:
            return float("nan"), float("nan"), 0, np.array([])
        vals = np.asarray(entry["metrics"][metric]["values"], dtype=np.float64)
        sigma = float(vals.std(ddof=1)) if vals.size > 1 else 0.0
        return _reduce(vals, reducer), sigma, int(vals.size), vals

    lz = df_overview.set_index("method")["latent_z_mean"].astype(float)
    if not all(a in lz.index for a in _ANCHOR_METHODS):
        print(f"[anchor_model] {dataset}-{condition}: overview lacks "
              f"visible/lwir rows — skipping slice", file=sys.stderr)
        return None
    vis_map, vis_std, vis_n, _ = _summary("visible")
    lw_map, lw_std, lw_n, _ = _summary("lwir")
    if not (np.isfinite(vis_map) and np.isfinite(lw_map)):
        print(f"[anchor_model] {dataset}-{condition}: no training anchors "
              f"(visible n={vis_n}, lwir n={lw_n}) — skipping slice", file=sys.stderr)
        return None

    lz_vis, lz_lw = float(lz["visible"]), float(lz["lwir"])
    span = lz_lw - lz_vis
    u = lw_map - vis_map
    best_modality = max(vis_map, lw_map)

    rel_lookup: dict[str, float] = {}
    if reliance is not None and not reliance.empty:
        sub = reliance[(reliance["dataset"] == dataset)
                       & (reliance["condition"] == condition)]
        rel_lookup = {str(r["method"]): float(r["thermal_reliance"])
                      for _, r in sub.iterrows()
                      if np.isfinite(r["thermal_reliance"])}

    rows = []
    for name in method_names:
        if name in _ANCHOR_METHODS:
            continue
        m_map, m_std, m_n, m_vals = _summary(name)
        if m_n == 0 and name not in overview_names:
            continue
        z = float(lz.get(name, np.nan))
        z_source = "proxies" if np.isfinite(z) else None
        if not np.isfinite(z) and name in rel_lookup:
            # Behavioral coordinate: ρ is anchored 0/1 by construction, so it
            # maps onto the same axis without the measured-lz normalisation.
            z, z_source = rel_lookup[name], "ablation"
            t = z
        else:
            t = (z - lz_vis) / span if span != 0 else float("nan")
        pred = vis_map + u * t
        rows.append({
            "dataset": dataset, "condition": condition, "method": name,
            "latent_z": z, "t": t, "z_source": z_source,
            "metric_value": m_map, "metric_std": m_std, "n_runs": m_n,
            "pred": pred, "residual": m_map - pred,
            "gain_over_best_modality": m_map - best_modality,
            "has_composition_axis": bool(np.isfinite(z)),
            "runs": m_vals,
        })
    frame = pd.DataFrame(rows)
    fit = frame.dropna(subset=["metric_value", "latent_z"])
    with_metric = frame.dropna(subset=["metric_value"])
    summary = {
        "dataset": dataset, "condition": condition,
        "n_methods": int(len(fit)),
        "visible_map": vis_map, "visible_n": vis_n,
        "lwir_map": lw_map, "lwir_n": lw_n,
        "u_lwir_minus_vis": u,
        "latent_z_visible": lz_vis, "latent_z_lwir": lz_lw,
        "best_modality": "lwir" if lw_map >= vis_map else "visible",
        "n_beat_best_modality": int((with_metric["gain_over_best_modality"] > 0).sum()),
        "n_with_metric": int(len(with_metric)),
    }
    if len(fit) >= 3:
        summary["r_latentz_metric"] = float(
            np.corrcoef(fit["latent_z"], fit["metric_value"])[0, 1])
        summary["rmse"] = float(np.sqrt((fit["residual"] ** 2).mean()))
        summary["mean_residual"] = float(fit["residual"].mean())
        sp = sstats.spearmanr(fit["latent_z"], fit["metric_value"])
        summary["spearman_latentz_metric"] = float(sp.statistic)
    return frame, summary


def pooled_stats(data: pd.DataFrame) -> dict:
    """Pooled fit quality: raw and within-slice-centered correlation."""
    fit = data.dropna(subset=["metric_value", "pred"]).copy()
    out = {"dataset": "POOLED", "condition": "-", "n_methods": int(len(fit))}
    if len(fit) < 4:
        return out
    out["r_pred_actual_raw"] = float(np.corrcoef(fit["pred"], fit["metric_value"])[0, 1])
    grp = fit.groupby(["dataset", "condition"])
    act_c = fit["metric_value"] - grp["metric_value"].transform("mean")
    pred_c = fit["pred"] - grp["pred"].transform("mean")
    out["r_pred_actual_within"] = float(np.corrcoef(pred_c, act_c)[0, 1])
    sp = sstats.spearmanr(pred_c, act_c)
    out["spearman_within"] = float(sp.statistic)
    out["spearman_within_p"] = float(sp.pvalue)
    out["rmse"] = float(np.sqrt((fit["residual"] ** 2).mean()))
    out["mean_residual"] = float(fit["residual"].mean())
    return out


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def plot_scatter(frames: list[tuple[pd.DataFrame, dict]], metric: str,
                 reducer: str, out_png: Path) -> None:
    n = len(frames)
    fig, axes = plt.subplots(1, n, figsize=(6.8 * n, 5.8))
    if n == 1:
        axes = [axes]
    for ax, (frame, summ) in zip(axes, frames):
        ds, cond = summ["dataset"], summ["condition"]
        color = _COLOR_MAP.get((ds, cond), "#444444")
        marker = _MARKER_MAP.get((ds, cond), "P")

        # Anchor line through the measured anchor coordinates, drawn across
        # the full axis so off-line methods read immediately.
        x0, x1 = summ["latent_z_visible"], summ["latent_z_lwir"]
        y0, y1 = summ["visible_map"], summ["lwir_map"]
        xs = np.array([-0.02, 1.02])
        slope = (y1 - y0) / (x1 - x0) if x1 != x0 else 0.0
        ax.plot(xs, y0 + slope * (xs - x0), "--", color="gray", alpha=0.8,
                zorder=1, label="anchor interpolation")
        ax.scatter([x0, x1], [y0, y1], s=110, c="#555555", marker="+",
                   linewidths=2.0, zorder=4)
        ax.annotate("visible", (x0, y0), textcoords="offset points",
                    xytext=(6, -12), fontsize=8, color="#555555")
        ax.annotate("lwir", (x1, y1), textcoords="offset points",
                    xytext=(-4, 8), fontsize=8, color="#555555")

        fit = frame.dropna(subset=["metric_value", "latent_z"])
        for _, r in fit.iterrows():
            # individual runs (faint), residual segment, method summary
            runs = np.asarray(r["runs"], dtype=np.float64)
            ax.scatter(np.full(runs.size, r["latent_z"]), runs, s=14,
                       c=color, alpha=0.25, zorder=2, linewidths=0)
            ax.plot([r["latent_z"], r["latent_z"]], [r["pred"], r["metric_value"]],
                    color=("#2ca02c" if r["residual"] >= 0 else "#d62728"),
                    alpha=0.75, linewidth=1.8, zorder=3)
            is_behavioral = r.get("z_source") == "ablation"
            ax.scatter([r["latent_z"]], [r["metric_value"]], s=85,
                       facecolors=("none" if is_behavioral else color),
                       edgecolors=(color if is_behavioral else "black"),
                       marker=marker, linewidths=(1.6 if is_behavioral else 0.6),
                       zorder=5)
            label = r["method"] + ("*" if is_behavioral else "")
            ax.annotate(label, (r["latent_z"], r["metric_value"]),
                        textcoords="offset points", xytext=(5, 4), fontsize=7,
                        alpha=0.9)
        r_txt = summ.get("r_latentz_metric", float("nan"))
        ax.set_title(f"{ds}-{cond}   u={summ['u_lwir_minus_vis']:+.3f}   "
                     f"r(latent_z, {metric})={r_txt:+.2f}   "
                     f"mean resid={summ.get('mean_residual', float('nan')):+.3f}",
                     fontsize=10)
        ax.set_xlabel("latent_z (calibrated thermal fraction)")
        ax.set_ylabel(f"{metric} ({reducer} per method)")
        ax.set_xlim(-0.02, 1.02)
        ax.grid(True, alpha=0.3)
    handles = [
        Line2D([0], [0], color="gray", linestyle="--", label="anchor interpolation"),
        Line2D([0], [0], color="#2ca02c", linewidth=2, label="residual > 0 (synergy)"),
        Line2D([0], [0], color="#d62728", linewidth=2, label="residual < 0 (fusion cost)"),
        Line2D([0], [0], marker="+", color="#555555", linestyle="",
               markersize=10, markeredgewidth=2, label="modality anchors"),
        Line2D([0], [0], marker="o", color="#666666", linestyle="",
               markerfacecolor="none", markeredgewidth=1.6, markersize=8,
               label="* behavioral z (modality ablation)"),
    ]
    axes[0].legend(handles=handles, loc="best", fontsize=8, framealpha=0.9)
    fig.suptitle("Anchor-interpolation model — is fusion better than linear "
                 "modality mixing?", fontsize=13)
    fig.tight_layout()
    fig.savefig(out_png, dpi=140)
    plt.close(fig)


def _dot_plot(fit: pd.DataFrame, value_col: str, xlabel: str, title: str,
              out_png: Path) -> None:
    """Horizontal per-method dot plot, one marker per slice.

    Methods without a composition axis (architectural fusion — no fused
    image, no latent_z) are drawn hollow so both families read at a glance.
    """
    order = (fit.groupby("method")[value_col].mean()
             .sort_values(ascending=True).index.tolist())
    ypos = {m: i for i, m in enumerate(order)}
    fig, ax = plt.subplots(figsize=(7.5, 0.5 * len(order) + 2.2))
    ax.axvline(0.0, color="gray", linestyle="--", alpha=0.7, zorder=1)
    for (ds, cond), sub in fit.groupby(["dataset", "condition"]):
        color = _COLOR_MAP.get((ds, cond), "#444444")
        marker = _MARKER_MAP.get((ds, cond), "P")
        for with_axis, ssub in sub.groupby("has_composition_axis"):
            ax.scatter(ssub[value_col], [ypos[m] for m in ssub["method"]],
                       s=70,
                       facecolors=(color if with_axis else "none"),
                       edgecolors=("black" if with_axis else color),
                       marker=marker, linewidths=(0.5 if with_axis else 1.6),
                       alpha=0.9, zorder=3,
                       label=(f"{ds}/{cond}" if with_axis else None))
    for m, i in ypos.items():
        ax.axhline(i, color="gray", alpha=0.12, zorder=0)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(order, fontsize=9)
    ax.set_xlabel(xlabel)
    ax.set_title(title, fontsize=11)
    handles, labels = ax.get_legend_handles_labels()
    handles.append(Line2D([0], [0], marker="o", color="#666666", linestyle="",
                          markerfacecolor="none", markeredgewidth=1.6,
                          markersize=8, label="architectural (no latent_z)"))
    labels.append("architectural (no latent_z)")
    ax.legend(handles, labels, fontsize=8, framealpha=0.9)
    ax.grid(True, axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_png, dpi=140)
    plt.close(fig)


def plot_residuals(data: pd.DataFrame, metric: str, out_png: Path) -> None:
    fit = data.dropna(subset=["metric_value", "residual"]).copy()
    if fit.empty:
        return
    _dot_plot(fit, "residual",
              f"residual = {metric} − anchor-interpolation prediction",
              "Fusion synergy per method (residual over modality-mixing line)",
              out_png)


def plot_gain(data: pd.DataFrame, metric: str, out_png: Path) -> None:
    """Axis-free comparison covering ALL trained methods (incl. early/middle)."""
    fit = data.dropna(subset=["metric_value"]).copy()
    if fit.empty:
        return
    _dot_plot(fit, "gain_over_best_modality",
              f"{metric} − best single modality (per slice)",
              "Does fusion beat the best single modality?  (all trained methods)",
              out_png)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Anchor-interpolation model: fused-method metric vs the "
                    "visible→lwir mixing line; residual = fusion synergy.")
    p.add_argument("--slices", nargs="+", default=list(_DEFAULT_SLICES),
                   help="dataset:condition pairs (default: kaist:day kaist:night llvip:night).")
    p.add_argument("--reports-dir", default=str(_DEFAULT_REPORTS),
                   help="Directory with the *_methods_overview.csv files.")
    p.add_argument("--report-dir", default=None,
                   help="Output directory (default: <reports-dir>/anchor_model).")
    p.add_argument("--equalization-vis", default="none")
    p.add_argument("--equalization-th", default="none")
    p.add_argument("--metric", default="mAP50-95",
                   choices=["P", "R", "mAP50", "mAP50-95"])
    p.add_argument("--reducer", default="mean", choices=["mean", "median", "p90"],
                   help="Per-method training-metric reducer. Default mean: with "
                        "n≈5 runs the p90 tail estimate is σ-noise dominated "
                        "and can flip slice-level correlations.")
    p.add_argument("--training-csv", default=str(DEFAULT_CSV_PATH))
    p.add_argument("--reliance-csv", default=None,
                   help="Optional dl_reliance summary CSV (analysis_dl_reliance) "
                        "giving architectural methods (early/middle/late/split) a "
                        "behavioral composition coordinate. Missing file = warn "
                        "and continue without it.")
    return p.parse_args()


def main() -> int:
    args = _parse_args()
    slices = _parse_slices(args.slices)
    reports_dir = Path(args.reports_dir)
    report_dir = Path(args.report_dir) if args.report_dir else reports_dir / "anchor_model"
    report_dir.mkdir(parents=True, exist_ok=True)
    training_csv = Path(args.training_csv)
    eq_tag = _equalization_tag(args.equalization_vis, args.equalization_th)

    reliance = None
    if args.reliance_csv:
        rel_path = Path(args.reliance_csv)
        if rel_path.exists():
            reliance = pd.read_csv(rel_path)
            print(f"[anchor_model] behavioral coordinates loaded for "
                  f"{len(reliance)} method-slices from {rel_path}")
        else:
            print(f"[anchor_model] reliance CSV not found ({rel_path}) — "
                  f"architectural methods stay off the composition axis",
                  file=sys.stderr)

    frames: list[tuple[pd.DataFrame, dict]] = []
    for ds, cond in slices:
        try:
            overview = _load_overview(reports_dir, ds, cond,
                                      args.equalization_vis, args.equalization_th)
        except FileNotFoundError as exc:
            print(f"[anchor_model] skip: {exc}", file=sys.stderr)
            continue
        if overview.empty:
            continue
        got = build_slice_frame(overview, ds, cond, eq_tag,
                                args.metric, args.reducer, training_csv,
                                reliance=reliance)
        if got is not None:
            frames.append(got)

    if not frames:
        print("[anchor_model] no usable slices", file=sys.stderr)
        return 2

    data = pd.concat([f for f, _ in frames], ignore_index=True)
    summaries = pd.DataFrame([s for _, s in frames] + [pooled_stats(data)])

    tag = f"{eq_tag}_{args.reducer}_{args.metric}".replace("/", "_")
    out_data = report_dir / f"anchor_model_data_{tag}.csv"
    out_summary = report_dir / f"anchor_model_summary_{tag}.csv"
    out_scatter = report_dir / f"anchor_model_scatter_{tag}.png"
    out_resid = report_dir / f"anchor_model_residuals_{tag}.png"
    out_gain = report_dir / f"anchor_model_gain_{tag}.png"

    data.drop(columns=["runs"]).to_csv(out_data, index=False, float_format="%.6g")
    summaries.to_csv(out_summary, index=False, float_format="%.6g")
    plot_scatter(frames, args.metric, args.reducer, out_scatter)
    plot_residuals(data, args.metric, out_resid)
    plot_gain(data, args.metric, out_gain)

    print(f"[anchor_model] data    -> {out_data}")
    print(f"[anchor_model] summary -> {out_summary}")
    print(f"[anchor_model] scatter -> {out_scatter}")
    print(f"[anchor_model] resid   -> {out_resid}")
    print(f"[anchor_model] gain    -> {out_gain}")
    with pd.option_context("display.width", 160):
        print(summaries.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
