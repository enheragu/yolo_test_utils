from __future__ import annotations

"""
Method-to-method similarity in raw proxy space.

Motivation: the latent map (latent_z × channel_redundancy) can separate
methods that are informationally near-equivalent.  Canonical example: on
LLVIP night the visible image collapses to ~one effective degree of freedom
(luminance), so per-pixel PCA over [B,G,R,T] spans ≈ {V, T} — structurally
the same content ``vt`` builds by hand.  ``channel_redundancy`` still splits
them (PCA orthogonalises channels, vt keeps an averaged third channel), yet a
detector's first convolution can undo any invertible linear channel mix, so
for detection they are near-equivalent.  The per-image proxy vectors DO
capture this affinity (pca↔vt are mutual nearest neighbours on llvip_night);
this analysis surfaces it directly instead of losing it in the 2D reduction.

Approach: paired per-image distances.  For every image evaluated under all
methods, take the z-scored 6-proxy vector per method and compute pairwise
Euclidean distances; average over images.  The result is a method×method
distance matrix ("how differently do two methods transform the same scene,
as seen by the proxies"), from which we emit:

  - ``method_distance_<tag>.csv``    full distance matrix.
  - ``method_nn_<tag>.csv``          top-k nearest neighbours per method.
  - ``method_dendrogram_<tag>.png``  average-linkage hierarchical clustering.
  - ``method_mds_<tag>.png``         2-D classical MDS embedding (deterministic,
                                     Torgerson) — the data-driven "fusion map".

Anchors (``visible``/``lwir``) are kept: they frame the embedding and make
the visible↔thermal direction readable without any calibration machinery.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.cluster import hierarchy
from scipy.spatial.distance import squareform

_SRC_DIR = Path(__file__).resolve().parents[2]
if str(_SRC_DIR) not in sys.path:
    sys.path.append(str(_SRC_DIR))

from Dataset_review.review_contribution.analysis_pca import (  # noqa: E402
    load_proxy_table, PROXY_KEYS, _default_cache_path,
)

_ANCHORS = ("visible", "lwir")


# ---------------------------------------------------------------------------
# Distance computation
# ---------------------------------------------------------------------------

def paired_distance_matrix(df: pd.DataFrame,
                           min_common: int = 30,
                           ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Mean per-image Euclidean distance between method proxy vectors.

    Proxies are z-scored over the full table first so no proxy dominates by
    scale.  Returns (distance matrix, n_common matrix).  Pairs sharing fewer
    than ``min_common`` images get NaN.
    """
    feats = df[list(PROXY_KEYS)].astype(float)
    z = (feats - feats.mean()) / feats.std(ddof=0)
    zdf = pd.concat([df[["method", "visible_path"]].reset_index(drop=True),
                     z.reset_index(drop=True)], axis=1)
    # Drop duplicate (method, image) rows (mixed caches) keeping the last.
    zdf = zdf.drop_duplicates(subset=["method", "visible_path"], keep="last")
    piv = zdf.pivot(index="visible_path", columns="method", values=list(PROXY_KEYS))

    methods = sorted(zdf["method"].unique())
    mats = {m: piv.loc[:, [(p, m) for p in PROXY_KEYS]].to_numpy() for m in methods}
    dist = pd.DataFrame(0.0, index=methods, columns=methods)
    ncom = pd.DataFrame(0, index=methods, columns=methods)
    for i, a in enumerate(methods):
        for b in methods[i + 1:]:
            A, B = mats[a], mats[b]
            mask = np.isfinite(A).all(axis=1) & np.isfinite(B).all(axis=1)
            n = int(mask.sum())
            ncom.loc[a, b] = ncom.loc[b, a] = n
            if n < min_common:
                dist.loc[a, b] = dist.loc[b, a] = np.nan
                continue
            d = float(np.linalg.norm(A[mask] - B[mask], axis=1).mean())
            dist.loc[a, b] = dist.loc[b, a] = d
    return dist, ncom


def nearest_neighbours(dist: pd.DataFrame, k: int = 3) -> pd.DataFrame:
    rows = []
    for m in dist.index:
        row = dist.loc[m].drop(m).dropna().sort_values()
        for rank, (other, d) in enumerate(row.head(k).items(), 1):
            rows.append({"method": m, "rank": rank,
                         "neighbour": other, "distance": float(d)})
    return pd.DataFrame(rows)


def classical_mds_2d(dist: pd.DataFrame) -> pd.DataFrame:
    """Deterministic 2-D embedding (Torgerson double centering)."""
    D = dist.to_numpy(dtype=np.float64)
    n = D.shape[0]
    J = np.eye(n) - np.ones((n, n)) / n
    B = -0.5 * J @ (D ** 2) @ J
    evals, evecs = np.linalg.eigh(B)
    order = np.argsort(evals)[::-1]
    evals, evecs = evals[order], evecs[:, order]
    coords = evecs[:, :2] * np.sqrt(np.maximum(evals[:2], 0.0))
    out = pd.DataFrame(coords, index=dist.index, columns=["dim1", "dim2"])
    total = float(np.abs(evals).sum()) or 1.0
    out.attrs["explained"] = (float(max(evals[0], 0.0)) / total,
                              float(max(evals[1], 0.0)) / total)
    return out


def orient_embedding(emb: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    """Flip axes so +dim1 points thermal-ward (readability convention)."""
    thermal = 1.0 - df.groupby("method")[["cont_vis_reg", "cont_vis_mi"]] \
                       .mean().mean(axis=1) / 100.0
    common = emb.index.intersection(thermal.index)
    for dim in ("dim1", "dim2"):
        r = np.corrcoef(emb.loc[common, dim], thermal.loc[common])[0, 1]
        if dim == "dim1" and np.isfinite(r) and r < 0:
            emb[dim] = -emb[dim]
    return emb


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def plot_dendrogram(dist: pd.DataFrame, tag: str, out_png: Path) -> None:
    condensed = squareform(dist.to_numpy(dtype=np.float64), checks=False)
    link = hierarchy.linkage(condensed, method="average")
    fig, ax = plt.subplots(figsize=(8.5, 0.42 * len(dist) + 2.0))
    hierarchy.dendrogram(link, labels=list(dist.index), orientation="right",
                         ax=ax, color_threshold=0.7 * float(link[:, 2].max()))
    ax.set_xlabel("mean per-image proxy distance (z-scored)")
    ax.set_title(f"Method similarity — average linkage — {tag}", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_png, dpi=140)
    plt.close(fig)


def plot_mds(emb: pd.DataFrame, tag: str, out_png: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.8, 6.8))
    ev = emb.attrs.get("explained", (float("nan"), float("nan")))
    for m, row in emb.iterrows():
        is_anchor = m in _ANCHORS
        ax.scatter([row["dim1"]], [row["dim2"]],
                   s=(120 if is_anchor else 85),
                   c=("#666666" if is_anchor else "#1f77b4"),
                   marker=("+" if is_anchor else "o"),
                   linewidths=(2.0 if is_anchor else 0.5),
                   edgecolors=(None if is_anchor else "black"),
                   zorder=3)
        ax.annotate(m, (row["dim1"], row["dim2"]), textcoords="offset points",
                    xytext=(6, 5), fontsize=8.5,
                    color=("#555555" if is_anchor else "black"))
    ax.set_xlabel(f"MDS dim 1 (~visible ↔ thermal)   [{ev[0]:.0%} of structure]")
    ax.set_ylabel(f"MDS dim 2   [{ev[1]:.0%}]")
    ax.set_title(f"Fusion-method map from per-image proxy distances — {tag}",
                 fontsize=11)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_png, dpi=140)
    plt.close(fig)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Method×method similarity (paired per-image proxy "
                    "distances): matrix, nearest neighbours, dendrogram, MDS map.")
    p.add_argument("--dataset", required=True, choices=["kaist", "llvip"])
    p.add_argument("--condition", required=True, choices=["day", "night", "all"])
    p.add_argument("--cache-file", default=None,
                   help="Override evaluation-cache path (.pkl).")
    p.add_argument("--report-dir", default=None,
                   help="Output dir (default: <cache-dir>/reports/method_similarity).")
    p.add_argument("--methods", nargs="*", default=None,
                   help="Optional subset of methods (default: all in cache).")
    p.add_argument("--min-common-images", type=int, default=30,
                   help="Minimum paired images for a distance to count (default 30).")
    p.add_argument("--top-k", type=int, default=3,
                   help="Nearest neighbours per method in the NN table (default 3).")
    return p.parse_args()


def main() -> int:
    args = _parse_args()
    cache_file = (Path(args.cache_file) if args.cache_file
                  else _default_cache_path(args.dataset, args.condition))
    if not cache_file.exists():
        print(f"[method_similarity] cache missing: {cache_file}", file=sys.stderr)
        return 2
    report_dir = (Path(args.report_dir) if args.report_dir
                  else cache_file.parent / "reports" / "method_similarity")
    report_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{args.dataset}_{args.condition}"

    method_filter = set(args.methods) | set(_ANCHORS) if args.methods else None
    df = load_proxy_table(cache_file, method_filter=method_filter,
                          drop_anchors=False)
    if df.empty:
        print("[method_similarity] no rows in cache", file=sys.stderr)
        return 2

    dist, ncom = paired_distance_matrix(df, min_common=args.min_common_images)
    # Methods with any NaN pair would break linkage/MDS — drop with a warning.
    bad = dist.index[dist.isna().any(axis=1)].tolist()
    if bad:
        print(f"[method_similarity] dropping methods with <{args.min_common_images} "
              f"common images against some pair: {bad}", file=sys.stderr)
        keep = [m for m in dist.index if m not in bad]
        dist = dist.loc[keep, keep]

    if len(dist) < 3:
        print("[method_similarity] fewer than 3 methods with full overlap",
              file=sys.stderr)
        return 2

    out_mat = report_dir / f"method_distance_{tag}.csv"
    out_nn = report_dir / f"method_nn_{tag}.csv"
    out_dendro = report_dir / f"method_dendrogram_{tag}.png"
    out_mds = report_dir / f"method_mds_{tag}.png"

    dist.to_csv(out_mat, float_format="%.4f")
    nn = nearest_neighbours(dist, k=args.top_k)
    nn.to_csv(out_nn, index=False, float_format="%.4f")
    plot_dendrogram(dist, tag, out_dendro)
    emb = orient_embedding(classical_mds_2d(dist), df)
    emb.reset_index(names="method").to_csv(
        report_dir / f"method_mds_coords_{tag}.csv", index=False,
        float_format="%.4f")
    plot_mds(emb, tag, out_mds)

    print(f"[method_similarity] {len(dist)} methods, "
          f"median common images = {int(np.median(ncom.to_numpy()[np.triu_indices(len(ncom), 1)]))}")
    print(f"[method_similarity] matrix     -> {out_mat}")
    print(f"[method_similarity] NN         -> {out_nn}")
    print(f"[method_similarity] dendrogram -> {out_dendro}")
    print(f"[method_similarity] MDS map    -> {out_mds}")
    top1 = nn[nn["rank"] == 1]
    for _, r in top1.iterrows():
        print(f"    {r['method']:16s} -> {r['neighbour']:16s} (d={r['distance']:.2f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
