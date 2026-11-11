#!/usr/bin/env python3
# encoding: utf-8
"""Inyección determinista de desalineamiento RGB-T en LLVIP.

Campaña de robustez al desalineamiento (scripts/HANDOFF_llvip_distortion_campaign.md):
se deforma UNA modalidad con transformadas muestreadas del desalineamiento real de KAIST
(sets nocturnos), dejando la otra y las labels intactas, de modo que la GT queda anclada a
la modalidad NO deformada. Cada nivel declara cuál deforma ('warped_modality'): 'dist75'
deforma el térmico; 'dist75vis' es su espejo y deforma el visible con la MISMA transformada
por imagen (mismo desplazamiento respecto a las labels que tuvo el térmico en 'dist75').

Diseño clave:
  - El pool (yolo_config/distortion/kaist_night_pool_p95.npz) guarda las matrices CRUDAS
    lwir->visible (CORRECTORAS). Aquí se les aplica, por nivel: escalado alpha
    (A' = I + (A-I)*a, t' = t*a), INVERSIÓN (inyectar = deshacer la corrección; el sesgo
    real de KAIST es lwir hacia -x/-y) y reescalado de rejilla 640->1280 (tx,ty *2;
    s y theta invariantes bajo S·T·S^-1 con S=diag(2,2)).
  - Muestreo determinista por imagen: blake2b(f"{CAMPAIGN_SEED}|{stem}") % N.
    SOLO el stem del fichero — el split NO entra en la clave: llvipToYolo deduplica
    imágenes entre splits por nombre (symlinks), así que la transformada debe ser
    función del nombre y de nada más.
  - Muestrear por ÍNDICE del pool (no parámetro a parámetro) preserva la correlación
    conjunta entre tx, ty, s y theta.

Este módulo no importa Dataset.constants (así es testeable sin sklearn y sin tocar la
cadena de imports del pipeline). Las rutas por defecto se derivan de la posición del
fichero o se pasan como argumento.

Uso CLI (verificación, solo lectura):
  python src/Dataset/LLVIP/llvip_distortion.py verify <dataset_root> [--level dist75] [--sample N]
"""
import hashlib
import os
import sys
from pathlib import Path

import cv2 as cv
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
POOL_PATH = REPO_ROOT / 'yolo_config' / 'distortion' / 'kaist_night_pool_p95.npz'

# Semilla de campaña: cambiarla cambia TODAS las transformadas asignadas -> es parte de la
# identidad del experimento y va registrada en el manifest y en results/run_opts.
CAMPAIGN_SEED = 'eeha_dist_v1'

# Carpetas de modalidad de la base LLVIP (= Dataset.constants lwir_folder_name y
# visible_folder_name; no se importan para no arrastrar la cadena de imports del pipeline).
MODALITIES = ('lwir', 'visible')

# Registro de niveles: la ÚNICA fuente de verdad de qué valores de --distortion_correct
# son tags de inyección (argument_parser valida contra esto). 'alpha_key' referencia un
# escalar guardado en el pool npz para que la derivación quede auditada en el fichero.
# 'warped_modality' es la modalidad que se deforma (una de MODALITIES).
LEVELS = {
    'dist75': {
        'alpha_key': 'alpha_p75',   # P75(d_mean)/P50(d_mean) del pool filtrado = 1.481290
        'grid_scale': 2.0,          # rejilla KAIST 640x512 -> LLVIP 1280x1024
        'invert': True,             # el pool es CORRECTOR; inyectar = aplicar su inversa
        'warped_modality': 'lwir',
    },
}
# Espejo de dist75: mismos parámetros (y la clave de muestreo no depende del nivel), así que
# cada imagen recibe la misma matriz; solo cambia la modalidad deformada.
LEVELS['dist75vis'] = {**LEVELS['dist75'], 'warped_modality': 'visible'}
assert all(spec['warped_modality'] in MODALITIES for spec in LEVELS.values())

LLVIP_SHAPE = (1280, 1024)          # (w, h) nativo de LLVIP


def is_distortion_tag(value):
    """True si value es un tag de nivel registrado (p.ej. 'dist75')."""
    return isinstance(value, str) and value in LEVELS


def warped_modality(level):
    """Modalidad que deforma un nivel registrado ('lwir' o 'visible')."""
    return LEVELS[level]['warped_modality']


_pool_cache = {}


def load_pool(pool_path=POOL_PATH):
    """Carga (cacheada) del pool. Devuelve dict con transforms (N,2,3) y metadatos."""
    key = str(pool_path)
    if key not in _pool_cache:
        with np.load(pool_path, allow_pickle=False) as z:
            _pool_cache[key] = {name: z[name] for name in z.files}
    return _pool_cache[key]


def pool_index_for_name(image_name, pool_size, campaign_seed=CAMPAIGN_SEED):
    """Índice determinista del pool para una imagen. Usa SOLO el stem (sin ruta ni
    extensión): misma imagen -> misma transformada, en cualquier split y formato."""
    stem = Path(str(image_name)).stem
    digest = hashlib.blake2b(f"{campaign_seed}|{stem}".encode(), digest_size=8).digest()
    return int.from_bytes(digest, 'big') % int(pool_size)


def _scale_affine(T, alpha):
    """A' = I + (A - I)*alpha ; t' = t*alpha (idéntico a scaleAffineTransform del repo)."""
    A = np.eye(2) + (T[:2, :2] - np.eye(2)) * alpha
    t = T[:2, 2] * alpha
    return np.hstack([A, t.reshape(2, 1)])


def _invert_affine(T):
    return np.linalg.inv(np.vstack([T, [0.0, 0.0, 1.0]]))[:2, :]


def transform_for_name(image_name, level, pool_path=POOL_PATH):
    """Matriz 2x3 FINAL (lista para cv2.warpAffine sobre la imagen LLVIP nativa) asignada
    a una imagen para un nivel dado. Determinista."""
    spec = LEVELS[level]
    pool = load_pool(pool_path)
    idx = pool_index_for_name(image_name, len(pool['transforms']))
    T = np.asarray(pool['transforms'][idx], dtype=np.float64)
    M = _scale_affine(T, float(pool[spec['alpha_key']]))
    if spec['invert']:
        M = _invert_affine(M)
    M = M.copy()
    M[:, 2] *= spec['grid_scale']
    return M


def apply_distortion(image, image_name, level, pool_path=POOL_PATH):
    """Warp de la imagen dada (la de la modalidad del nivel, gris o color; quién llama decide
    con warped_modality). BORDER_REPLICATE (sin mosaico: no reproducir el artefacto de KAIST)
    + INTER_LINEAR. La imagen debe ser la LLVIP nativa (1280x1024)."""
    M = transform_for_name(image_name, level, pool_path)
    h, w = image.shape[:2]
    return cv.warpAffine(image, M, (w, h), flags=cv.INTER_LINEAR,
                         borderMode=cv.BORDER_REPLICATE)


def manifest_data(level, pool_path=POOL_PATH):
    """Receta completa del nivel, para distortion_manifest.yaml y para results/run_opts."""
    spec = LEVELS[level]
    pool = load_pool(pool_path)
    sha = hashlib.sha256(open(pool_path, 'rb').read()).hexdigest()
    intact = next(m for m in MODALITIES if m != spec['warped_modality'])
    return {
        'distortion_level': level,
        'campaign_seed': CAMPAIGN_SEED,
        'hash_algorithm': 'blake2b(digest_size=8) sobre "seed|stem" % N',
        'alpha': float(pool[spec['alpha_key']]),
        'alpha_key': spec['alpha_key'],
        'grid_scale': spec['grid_scale'],
        'invert': bool(spec['invert']),
        'border_mode': 'BORDER_REPLICATE',
        'interpolation': 'INTER_LINEAR',
        'warped_modality': f"{spec['warped_modality']} ({intact} y labels intactos)",
        'pool_file': os.path.relpath(str(pool_path), str(REPO_ROOT)),
        'pool_sha256': sha,
        'pool_n': int(len(pool['transforms'])),
        'pool_filter': f"d_mean > p{float(pool['p_filter']):.0f} descartado "
                       f"(corte {float(pool['p_filter_cut_px']):.2f}px de {int(pool['n_raw'])})",
        'source_repo': str(pool['source_repo']),
        'source_commit': str(pool['source_commit']),
    }


def write_manifest(dataset_root, level, pool_path=POOL_PATH):
    """Escribe distortion_manifest.yaml en la raíz del dataset generado."""
    import yaml
    path = os.path.join(dataset_root, 'distortion_manifest.yaml')
    with open(path, 'w') as f:
        yaml.safe_dump(manifest_data(level, pool_path), f, sort_keys=False,
                       allow_unicode=True)
    return path


def dump_per_image_table(image_names, out_path, level, pool_path=POOL_PATH):
    """Tabla (npz) de auditoría: matriz final por imagen."""
    names = sorted({Path(str(n)).stem for n in image_names})
    mats = np.stack([transform_for_name(n, level, pool_path) for n in names])
    np.savez_compressed(out_path, names=np.array(names), transforms=mats,
                        level=np.str_(level), campaign_seed=np.str_(CAMPAIGN_SEED))
    return out_path


# ----------------------------- verificación ---------------------------------

def _reencode_jpg(img):
    """Reproduce el ciclo imwrite('.jpg')->imread del pipeline de generación: la base
    LLVIP se escribe como JPEG, así que la igualdad se comprueba contra la RE-CODIFICACIÓN
    del resultado esperado, nunca contra los bytes/píxeles del warp en memoria."""
    ok, buf = cv.imencode('.jpg', img)
    if not ok:
        raise RuntimeError('imencode fallo')
    flags = cv.IMREAD_GRAYSCALE if img.ndim == 2 else cv.IMREAD_COLOR
    return cv.imdecode(buf, flags)


def _find_raw(raw_root, data_type, stem):
    for split_dir in ('train', 'test'):
        p = os.path.join(raw_root, data_type, split_dir, f"{stem}.jpg")
        if os.path.exists(p):
            return p
    return None


def verify_dataset(dataset_root, level=None, raw_root=None, sample=25,
                   splits=None, rng_seed=0, tolerance=2.0, strict=False,
                   rgb_eq='none', thermal_eq='none'):
    """Verifica por píxeles que el dataset generado es el que debe ser.

    level None  -> se espera SIN distorsión (cada modalidad == eq(crudo) re-codificado).
    level tag   -> la modalidad del nivel (warped_modality) == eq(warp(crudo)) re-codificado
                   (warp ANTES de la eq, el mismo orden que el pipeline de generación); la
                   otra == eq(crudo).

    rgb_eq/thermal_eq deben ser la receta con la que se generó el dataset (la de
    .dataset_generation_options.cache / la entrada de cola) — el primer uso en frío
    detectó precisamente un dataset con CLAHE térmico al asumir 'none'.

    Compara contra la matriz de transform_for_name (la misma fuente que usa la
    generación via apply_distortion, serializada en el manifest) — nunca contra tablas
    de documentación. La igualdad esperada es EXACTA tras re-codificar; 'tolerance'
    (diff media por píxel) solo acota diferencias de versión de libjpeg.

    Devuelve un informe dict; con strict=True lanza RuntimeError si algo no cuadra
    (modo generación: mejor abortar que entrenar 10 días sobre datos malos)."""
    if raw_root is None:
        raw_root = os.path.expanduser('~/eeha/LLVIP')

    def _eq(img, kind, which):
        if str(kind).lower() == 'none':
            return img
        # import perezoso: th_equalization arrastra la cadena de imports del pipeline
        sys.path.insert(0, str(REPO_ROOT / 'src'))
        from Dataset.th_equalization import th_equalization, rgb_equalization
        return th_equalization(img, kind) if which == 'lwir' else rgb_equalization(img, kind)
    if splits is None:
        splits = [d.name for d in os.scandir(dataset_root)
                  if d.is_dir() and (d.name.startswith('train') or d.name.startswith('test'))]

    rng = np.random.default_rng(rng_seed)
    report = {'dataset_root': str(dataset_root), 'level': level, 'splits': {},
              'checked': 0, 'exact': 0, 'within_tolerance': 0, 'failures': []}

    for split in sorted(splits):
        for data_type in ('lwir', 'visible'):
            img_dir = os.path.join(dataset_root, split, data_type, 'images')
            if not os.path.isdir(img_dir):
                continue
            names = sorted(os.listdir(img_dir))
            if not names:
                report['failures'].append(f"{split}/{data_type}: vacío")
                continue
            picks = [names[i] for i in rng.choice(len(names), min(sample, len(names)),
                                                  replace=False)]
            key = f"{split}/{data_type}"
            report['splits'][key] = {'n_total': len(names), 'n_checked': len(picks),
                                     'symlinks': 0}
            for name in picks:
                path = os.path.join(img_dir, name)
                if os.path.islink(path):
                    report['splits'][key]['symlinks'] += 1
                stem = Path(name).stem
                raw_path = _find_raw(raw_root, data_type, stem)
                if raw_path is None:
                    report['failures'].append(f"{key}/{name}: crudo no encontrado")
                    continue
                flags = cv.IMREAD_GRAYSCALE if data_type == 'lwir' else cv.IMREAD_COLOR
                expected = cv.imread(raw_path, flags)
                got = cv.imread(path, flags)
                kind = thermal_eq if data_type == 'lwir' else rgb_eq
                if expected is None or got is None:
                    report['failures'].append(f"{key}/{name}: imread None")
                    continue
                if level is not None and data_type == warped_modality(level):
                    expected = apply_distortion(expected, name, level)   # eq DESPUÉS del warp
                # EEHA (2026-10-29): misma receta que la base desde el parche eq2 (18-oct,
                # llvip_to_yolo_annotations.processLineImages): con eq, eq -> ida y vuelta JPEG -> eq,
                # guardada en PNG; sin eq, la ida y vuelta JPEG de siempre. Antes se esperaba
                # JPEG(eq(.)), que solo cuadra sin ecualizar.
                if str(kind).lower() != 'none':
                    expected = _eq(_reencode_jpg(_eq(expected, kind, data_type)), kind, data_type)
                else:
                    expected = _reencode_jpg(expected)
                report['checked'] += 1
                if got.shape != expected.shape:
                    report['failures'].append(f"{key}/{name}: shape {got.shape} != {expected.shape}")
                    continue
                if np.array_equal(got, expected):
                    report['exact'] += 1
                else:
                    diff = float(np.abs(got.astype(np.int16) - expected.astype(np.int16)).mean())
                    if diff <= tolerance:
                        report['within_tolerance'] += 1
                    else:
                        report['failures'].append(f"{key}/{name}: diff media {diff:.2f} > {tolerance}")

    report['ok'] = not report['failures'] and report['checked'] > 0
    if strict and not report['ok']:
        raise RuntimeError(f"[llvip_distortion.verify_dataset] FALLO: {report['failures'][:5]} "
                           f"({len(report['failures'])} fallos de {report['checked']} comprobadas)")
    return report


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    v = sub.add_parser('verify', help='verificación por píxeles (solo lectura)')
    v.add_argument('dataset_root')
    v.add_argument('--level', default=None, choices=list(LEVELS) + [None])
    v.add_argument('--sample', type=int, default=25)
    v.add_argument('--splits', nargs='*', default=None)
    v.add_argument('--rgb-eq', default='none', choices=['none', 'clahe', 'expand'])
    v.add_argument('--thermal-eq', default='none', choices=['none', 'clahe', 'expand'])
    args = ap.parse_args()

    rep = verify_dataset(args.dataset_root, level=args.level, sample=args.sample,
                         splits=args.splits, rgb_eq=args.rgb_eq,
                         thermal_eq=args.thermal_eq)
    for k, s in rep['splits'].items():
        print(f"  {k:<32} total={s['n_total']:>6}  comprobadas={s['n_checked']:>3}  symlinks={s['symlinks']}")
    print(f"comprobadas={rep['checked']}  exactas={rep['exact']}  "
          f"en_tolerancia={rep['within_tolerance']}  fallos={len(rep['failures'])}")
    for f in rep['failures'][:10]:
        print(f"  FALLO: {f}")
    print('OK' if rep['ok'] else 'KO')
    sys.exit(0 if rep['ok'] else 1)
