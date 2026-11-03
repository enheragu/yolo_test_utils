#!/usr/bin/env python3
# encoding: utf-8
"""
    Synthetic PROBE fusions with a known thermal fraction alpha.

    These are not meant to compete with the real fusion methods: they are the
    reference points of the anchor-interpolation model used in
    Dataset_review/review_contribution (mAP ~ mAP_visible + u * latent_z, with
    u = mAP_lwir - mAP_visible).  Measured latent_z of the trained methods
    clusters in a narrow band of the composition axis (~0.31-0.52 on
    llvip-night, ~0.06-0.78 on kaist), so the interpolation line is fitted with
    no leverage at the extremes and its shape cannot be tested.  Training these
    probes places points of KNOWN alpha on the empty parts of the axis, which
    turns the assumed straight line into a MEASURED reference curve; residuals
    of the real methods against that curve are then a calibrated "synergy"
    score instead of a residual against an untested assumption.

    The families mirror EXACTLY the synthetic families the contribution
    calibration is fitted on: Dataset_review.review_contribution.calibration
    imports the builders below, so a probe image generated here and a
    calibration sample of the same alpha are the same image (up to the uint8
    quantization of the stored PNG).  That is the point of sharing the code:
    latent_z is calibrated to recover alpha, so for these options the true
    composition coordinate is known by construction and
    "does latent_z recover the composition?" becomes measurable.

      blend_a<pct>   F = (1-a).V + a.T_rgb                 global per-pixel mix
      concat_a<pct>  per-channel substitution / 50-50 mix   alpha = thermal share of channels
      geom_a<pct>    F = V^(1-a) . T_rgb^a                  nonlinear mixing, same alpha
      freq_a<pct>    DWT: blended approximation +           detail selection, same alpha
                     alpha-biased max-abs details

    The two anchors are NOT re-generated here: alpha = 0 is the `visible`
    option and alpha = 1 is `lwir` (thermal replicated to 3 channels), both
    already trained on every slice.

    Channel indices in the concat patterns are POSITIONAL: channel 0 is B in
    this (OpenCV/BGR) path and R in the calibration (RGB) path.  Alpha is
    unaffected -- only which colour channel is sacrificed changes -- and the
    calibration averages over the channel permutations of each alpha group.
"""

import numpy as np
import pywt

from Dataset.decorators import save_image_if_path


# --- Core builders (float64, [0, 1]) ----------------------------------------
#
# visual: (H, W, 3), lwir: (H, W).  These are the single source of truth for
# both the calibration synthetics and the trained probe options; keep them
# free of any repo-level dependency so calibration.py can import them without
# dragging the dataset-generation stack in.

def blend_fused(visual, lwir, alpha):
    """Linear per-pixel blend: F = (1-a).V + a.T_rgb."""
    a = float(alpha)
    lwir_rgb = np.repeat(lwir[..., None], 3, axis=2)
    return np.clip((1.0 - a) * visual + a * lwir_rgb, 0.0, 1.0)


def nonlinear_fused(visual, lwir, alpha):
    """Nonlinear (geometric mean) blend: V^(1-a) . T_rgb^a.

    Epsilon floor avoids 0^x = NaN.
    """
    eps = 1e-8
    a = float(alpha)
    lwir_rgb = np.repeat(lwir[..., None], 3, axis=2)
    fused = np.power(visual + eps, 1.0 - a) * np.power(lwir_rgb + eps, a)
    return np.clip(fused, 0.0, 1.0)


def channel_concat_fused(visual, lwir, pattern):
    """Build a 3-channel image by concatenating visible/thermal channels.

    *pattern* is a 3-tuple where each element is one of:
      "v0","v1","v2" — visible channel (positional, see module docstring)
      "t"            — thermal (replicated)
      "m0","m1","m2" — 50/50 mix of that visible channel with thermal
    """
    source = {
        "v0": visual[..., 0], "v1": visual[..., 1], "v2": visual[..., 2],
        "t": lwir,
        "m0": 0.5 * visual[..., 0] + 0.5 * lwir,
        "m1": 0.5 * visual[..., 1] + 0.5 * lwir,
        "m2": 0.5 * visual[..., 2] + 0.5 * lwir,
    }
    return np.stack([source[p] for p in pattern], axis=2)


def freq_blend_fused(visual, lwir, alpha, wavelet="db1"):
    """Frequency-domain blend via nonlinear detail selection.

    Linear blending of DWT coefficients is equivalent to linear pixel blending
    because DWT is a linear operator (blend is a no-op in the transform
    domain).  To produce a genuinely different signal we apply a nonlinear
    rule on the detail subbands:

      - Approximation (cA): linear blend (1-α)·cA_v + α·cA_t  — controls
        luminance, must remain smooth.
      - Details (cH, cV, cD): α-weighted max-abs selection, i.e. at each
        coefficient location we pick the source with larger magnitude, with
        α biasing the choice toward thermal.  This mirrors the `wavelet_max`
        fusion method and exercises `freq`/`spectral` proxies differently
        from the linear blend.
    """
    H, W = visual.shape[:2]
    a = float(alpha)
    fused_channels = []
    for ch in range(3):
        v_ch = visual[..., ch]
        cA_v, (cH_v, cV_v, cD_v) = pywt.dwt2(v_ch, wavelet)
        cA_t, (cH_t, cV_t, cD_t) = pywt.dwt2(lwir, wavelet)
        cA = (1.0 - a) * cA_v + a * cA_t

        def _detail_select(c_v, c_t):
            # α-biased max-abs: compare |c_t|*α to |c_v|*(1-α) and pick the
            # coefficient with larger effective magnitude.
            mask = (np.abs(c_t) * a) > (np.abs(c_v) * (1.0 - a))
            return np.where(mask, c_t, c_v)

        cH = _detail_select(cH_v, cH_t)
        cV = _detail_select(cV_v, cV_t)
        cD = _detail_select(cD_v, cD_t)
        rec = pywt.idwt2((cA, (cH, cV, cD)), wavelet)
        fused_channels.append(rec[:H, :W])
    fused = np.stack(fused_channels, axis=2)
    return np.clip(fused, 0.0, 1.0)


# Channel-concatenation patterns for calibration.  Each entry is
# (channel_sources, alpha_thermal) where channel_sources is a 3-tuple of
# "v0","v1","v2" (visible channels), "t" (thermal replicated), or
# "m0","m1","m2" (50/50 mix of that visible channel with thermal).
# Alpha reflects the effective thermal fraction: v=0, m=0.5, t=1 per channel.
CHANNEL_CONCAT_PATTERNS = [
    # Pure substitution (original set)
    (("v0", "v1", "v2"), 0.0),          # α = 0/3
    (("v0", "v1", "t"),  1.0 / 3.0),    # α = 1/3
    (("v0", "t",  "v2"), 1.0 / 3.0),
    (("t",  "v1", "v2"), 1.0 / 3.0),
    (("v0", "t",  "t"),  2.0 / 3.0),    # α = 2/3
    (("t",  "v1", "t"),  2.0 / 3.0),
    (("t",  "t",  "v2"), 2.0 / 3.0),
    (("t",  "t",  "t"),  1.0),          # α = 3/3
    # Intra-channel 50/50 mix — fills gaps between substitution points
    (("v0", "v1", "m2"), 1.0 / 6.0),    # α = 0.5/3  (one channel half-mixed)
    (("v0", "m1", "v2"), 1.0 / 6.0),
    (("m0", "v1", "v2"), 1.0 / 6.0),
    (("v0", "m1", "t"),  1.0 / 2.0),    # α = 1.5/3  (one replaced + one mixed)
    (("m0", "v1", "t"),  1.0 / 2.0),
    (("m0", "t",  "v2"), 1.0 / 2.0),
    (("m0", "t",  "t"),  5.0 / 6.0),    # α = 2.5/3  (two replaced + one mixed)
    (("t",  "m1", "t"),  5.0 / 6.0),
    (("t",  "t",  "m2"), 5.0 / 6.0),
]


# --- uint8 adapters ---------------------------------------------------------

def _as_float01(image):
    return np.clip(image.astype(np.float64) / 255.0, 0.0, 1.0)


def _as_uint8(image_f):
    return np.clip(np.rint(image_f * 255.0), 0, 255).astype(np.uint8)


# --- Probe grid -------------------------------------------------------------
#
# Alphas chosen to cover the parts of the composition axis the trained methods
# leave empty (measured latent_z, no_equalization: llvip-night 0.03-0.52,
# kaist-day 0.08-0.73, kaist-night 0.06-0.78) plus mid points to resolve the
# SHAPE of mAP(alpha) between the two anchors.  Registering the full grid costs
# nothing: an option is only generated when a queue entry asks for it.

BLEND_ALPHAS = (0.05, 0.10, 0.20, 0.35, 0.50, 0.65, 0.80, 0.90)
# 0.05 added 2026-10-05: the measured llvip-night curve is concave and steepest in [0, 0.10]
# (visible 0.516 -> blend_a10 0.587 mAP50-95, half of the visible->lwir gap), and the trained
# methods with the lowest latent_z (sobel_weighted ~0.03) sit in that unsampled stretch.
# Measured on llvip-night pairs (cont_vis, 100 = pure visible):
#   alpha  0.10   0.50   0.90
#   blend  91.2   55.6   18.5
#   geom   78.1   46.6   18.7
# alpha=0.10 is where the two families separate MOST (the geometric mean is pulled toward the
# darker source and night visible is dark), so it carries the "same nominal alpha, different
# structure" question.  alpha=0.90 is the opposite extreme and is kept ON PURPOSE as the
# NEGATIVE CONTROL: there both families land on the same composition (18.7 vs 18.5) and the
# images differ by only ~1.9 levels on average -- yet the p99 difference is 18 levels,
# concentrated on the brightest pixels (the pedestrians).  Training it measures the
# cross-option noise floor, which the 5 reps of a single option CANNOT give (they share one
# generated dataset, so they only carry seed noise).  Without that floor, a residual gap
# between two methods cannot be told apart from generation-to-generation noise.
GEOM_ALPHAS = (0.10, 0.25, 0.50, 0.75, 0.90)
# One canonical pattern per concat alpha group (the first of its permutation
# group in CHANNEL_CONCAT_PATTERNS): keeps distinct visible channels for as
# long as possible, which the README flags as carrying more visible content
# than duplicating one channel.
CONCAT_PATTERNS = {
    17: ("v0", "v1", "m2"),
    33: ("v0", "v1", "t"),
    50: ("v0", "m1", "t"),
    67: ("v0", "t",  "t"),
    83: ("m0", "t",  "t"),
}
CONCAT_ALPHAS = {17: 1.0 / 6.0, 33: 1.0 / 3.0, 50: 1.0 / 2.0, 67: 2.0 / 3.0, 83: 5.0 / 6.0}
# freq_blend (added 2026-10-05): the only calibration family without trained probes.  Same
# alpha as blend on the approximation band, but alpha-biased max-abs selection of the DWT
# details -- the mechanism of `wavelet_max`, the method with the most negative residual
# against the measured blend curve on llvip-night.
FREQ_ALPHAS = (0.20, 0.50, 0.80)


def _make_blend_probe(alpha, name):
    @save_image_if_path
    def _combine(visible_image, thermal_image):
        fused = blend_fused(_as_float01(visible_image), _as_float01(thermal_image), alpha)
        return _as_uint8(fused)
    # Distinct qualname per probe: Dataset.constants._fusion_method_fingerprint
    # hashes module|qualname|source, so each option gets its own version tag
    # while a change to the shared builder still moves all of them.
    _combine.__name__ = f"combine_{name}"
    _combine.__qualname__ = f"combine_{name}"
    return _combine


def _make_geom_probe(alpha, name):
    @save_image_if_path
    def _combine(visible_image, thermal_image):
        fused = nonlinear_fused(_as_float01(visible_image), _as_float01(thermal_image), alpha)
        return _as_uint8(fused)
    _combine.__name__ = f"combine_{name}"
    _combine.__qualname__ = f"combine_{name}"
    return _combine


def _make_concat_probe(pattern, name):
    @save_image_if_path
    def _combine(visible_image, thermal_image):
        fused = channel_concat_fused(_as_float01(visible_image), _as_float01(thermal_image), pattern)
        return _as_uint8(fused)
    _combine.__name__ = f"combine_{name}"
    _combine.__qualname__ = f"combine_{name}"
    return _combine


def _make_freq_probe(alpha, name):
    @save_image_if_path
    def _combine(visible_image, thermal_image):
        fused = freq_blend_fused(_as_float01(visible_image), _as_float01(thermal_image), alpha)
        return _as_uint8(fused)
    _combine.__name__ = f"combine_{name}"
    _combine.__qualname__ = f"combine_{name}"
    return _combine


# name -> nominal composition metadata, for the analysis side (known alpha).
PROBE_METHODS = {}
review_contribution_options = {}

for _alpha in BLEND_ALPHAS:
    _name = f"blend_a{int(round(_alpha * 100)):02d}"
    review_contribution_options[_name] = {'merge': _make_blend_probe(_alpha, _name), 'extension': '.png'}
    PROBE_METHODS[_name] = {'family': 'blend', 'alpha': float(_alpha), 'pattern': None}

for _alpha in GEOM_ALPHAS:
    _name = f"geom_a{int(round(_alpha * 100)):02d}"
    review_contribution_options[_name] = {'merge': _make_geom_probe(_alpha, _name), 'extension': '.png'}
    PROBE_METHODS[_name] = {'family': 'geom', 'alpha': float(_alpha), 'pattern': None}

for _pct, _pattern in CONCAT_PATTERNS.items():
    _name = f"concat_a{_pct:02d}"
    review_contribution_options[_name] = {'merge': _make_concat_probe(_pattern, _name), 'extension': '.png'}
    PROBE_METHODS[_name] = {'family': 'concat', 'alpha': float(CONCAT_ALPHAS[_pct]), 'pattern': _pattern}

for _alpha in FREQ_ALPHAS:
    _name = f"freq_a{int(round(_alpha * 100)):02d}"
    review_contribution_options[_name] = {'merge': _make_freq_probe(_alpha, _name), 'extension': '.png'}
    PROBE_METHODS[_name] = {'family': 'freq', 'alpha': float(_alpha), 'pattern': None}

del _alpha, _name, _pct, _pattern


def probe_alpha(method_name):
    """Nominal thermal fraction of a probe option, or None if not a probe.

    `visible` / `lwir` are the anchors of the same axis and answer 0.0 / 1.0.
    """
    if method_name == 'visible':
        return 0.0
    if method_name in ('lwir', 'lwir_npy'):
        return 1.0
    entry = PROBE_METHODS.get(method_name)
    return entry['alpha'] if entry else None
