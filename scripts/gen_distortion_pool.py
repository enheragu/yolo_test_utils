#!/usr/bin/env python3
# encoding: utf-8
"""Genera yolo_config/distortion/kaist_night_pool_p95.npz — el pool de transformadas para
la campaña de distorsión LLVIP (ver scripts/HANDOFF_llvip_distortion_campaign.md).

Fuente: transformadas lwir→visible (CORRECTORAS) estimadas por optical flow en el repo
multiespectral_correction. Aquí solo se filtra y se empaqueta; el escalado α, la INVERSIÓN
(pasar de corregir a inyectar) y el ×2 de rejilla los aplica en runtime
src/Dataset/LLVIP/llvip_distortion.py — el pool guarda las matrices CRUDAS para que un
cambio de nivel no requiera regenerar el fichero.

Receta congelada:
  - Solo sets NOCTURNOS (set03/04/05/09/10/11): LLVIP es night-only.
  - Filtro d_mean > p95 (outliers de optical flow por objetos móviles etiquetados,
    ver multiespectral_correction/src/03_computeTransform.py).
  - alpha_p75 = P75(d_mean)/P50(d_mean) del pool filtrado (nivel 'dist75').

Reproducible: mismo pkl de entrada -> mismo npz bit a bit (orden fijo, sin aleatoriedad).
"""
import glob
import hashlib
import os
import pickle
import subprocess
import sys

import numpy as np

SRC_DIR = os.path.expanduser('~/eeha/multiespectral_correction')
TRANSFORM_GLOB = os.path.join(SRC_DIR, 'data/transform/transform_*.pkl')
NIGHT_SETS = ('set03', 'set04', 'set05', 'set09', 'set10', 'set11')
P_FILTER = 95.0

OUT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        '..', 'yolo_config', 'distortion', 'kaist_night_pool_p95.npz')

# d_mean: desplazamiento medio del campo sobre una rejilla 17x13 de la imagen KAIST 640x512
GRID_W, GRID_H = 640, 512
_gx, _gy = np.meshgrid(np.linspace(0, GRID_W - 1, 17), np.linspace(0, GRID_H - 1, 13))
_PTS = np.stack([_gx.ravel(), _gy.ravel(), np.ones(_gx.size)], 0)


def d_mean(T):
    return float(np.linalg.norm(T @ _PTS - _PTS[:2], axis=0).mean())


def main():
    files = sorted(glob.glob(TRANSFORM_GLOB))
    night_files = [f for f in files if os.path.basename(f).split('_')[1] in NIGHT_SETS]
    if not night_files:
        sys.exit(f"No hay pkl nocturnos en {TRANSFORM_GLOB}")

    keys, mats = [], []
    for f in night_files:
        with open(f, 'rb') as fh:
            data = pickle.load(fh)
        # Orden determinista dentro de cada pkl (los dict de pickle conservan orden de
        # inserción, que no está garantizado estable entre regeneraciones del pkl).
        for k in sorted(data.keys()):
            keys.append(k)
            mats.append(np.asarray(data[k], dtype=np.float64))

    mats = np.stack(mats)                      # (N, 2, 3) lwir->visible (correctoras)
    dm = np.array([d_mean(T) for T in mats])
    cut = np.percentile(dm, P_FILTER)
    keep = dm <= cut

    pool = mats[keep]
    pool_dm = dm[keep]
    pool_keys = np.array([keys[i] for i in np.where(keep)[0]])

    alpha_p75 = float(np.percentile(pool_dm, 75) / np.median(pool_dm))

    try:
        commit = subprocess.check_output(['git', '-C', SRC_DIR, 'rev-parse', '--short', 'HEAD'],
                                         text=True).strip()
    except Exception:
        commit = 'unknown'

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    np.savez_compressed(
        OUT_PATH,
        transforms=pool,                       # (N,2,3) float64, CRUDAS (correctoras)
        d_mean=pool_dm,                        # d_mean de cada una sobre rejilla 640x512
        source_keys=pool_keys,                 # '/setXX/VXXX/lwir/IXXXXX.jpg' de origen
        alpha_p75=np.float64(alpha_p75),
        p_filter=np.float64(P_FILTER),
        p_filter_cut_px=np.float64(cut),
        n_raw=np.int64(len(mats)),
        night_sets=np.array(NIGHT_SETS),
        grid_shape=np.array([GRID_W, GRID_H]),
        source_repo=np.str_('github.com/enheragu/multiespectral_correction'),
        source_commit=np.str_(commit),
    )

    sha = hashlib.sha256(open(OUT_PATH, 'rb').read()).hexdigest()[:16]
    print(f"pool: N={len(pool)} (de {len(mats)}, corte p{P_FILTER:.0f}={cut:.2f}px)")
    print(f"d_mean @640: p50={np.median(pool_dm):.3f} p75={np.percentile(pool_dm, 75):.3f} "
          f"p90={np.percentile(pool_dm, 90):.3f} max={pool_dm.max():.3f}")
    print(f"alpha_p75 = {alpha_p75:.6f}")
    print(f"source_commit = {commit}")
    print(f"-> {os.path.normpath(OUT_PATH)}  sha256[:16]={sha}")


if __name__ == '__main__':
    main()
