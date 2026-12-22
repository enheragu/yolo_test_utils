#!/usr/bin/env python3
# encoding: utf-8
"""
Export the per-run files of a list of training runs into a folder ready for a data deposit (e.g. Zenodo).

For each run it collects the training configuration, the per-epoch training curves, the standard COCO evaluation
and the saved detections of the validation the GUI uses, and packs them into a few files. Weights and images are
not exported. Nothing is computed here: every value is copied from the files of the run.

Input: a tab-separated file with a header and one row per run, with at least the columns
    group     variance group (folder under the runs root, e.g. no_equalization/variance_kaist_pca_day)
    rep       training folder name inside the group
    results   path of the results.yaml of the validation the GUI shows for the run (the training folder itself,
              or a re-validation inside it such as npzfix/<name>/results.yaml)
and optionally
    bundle    name of the predictions archive the run goes to (default: 'predictions')
Other columns are ignored. Which runs to export, and why, is decided outside this script.

Output (the folder must not exist):
    configs.jsonl.gz          one line per run: group, rep, train_folder, val_folder (relative to the runs root),
                              args (args.yaml of the training), run_opts (run_opts.yaml) and validation (the
                              validation settings stored in its results.yaml)
    curves.jsonl.gz           one line per run: group, rep, columns, rows (results.csv of the training: losses,
                              validation metrics and learning rates per epoch)
    coco_eval.jsonl           one line per run: group, rep and the coco_eval.json of its validation
    predictions_<bundle>.zip  one member <group>/<rep>.json.gz per run: the detections in COCO results format
                              (image_id = image file name without extension), stored without recompression
    manifest.tsv              one row per run: files used, predictions md5 and number of detections
    export_info.json          repository version, date, command and counts

Absolute paths inside the exported YAML values are rewritten: the repository root becomes 'yolo_test_utils',
a runs root becomes 'runs/detect', the home folder becomes '~', and any other absolute path keeps only its file
name.

Checks (the export stops at the first failure): (group, rep) unique; every run has args.yaml, run_opts.yaml,
results.csv, predictions and coco_eval.json; the md5 of the predictions equals the one recorded in its
coco_eval.json.

Usage (from the repository root, like the other scripts of src/):
    python src/export_runs_deposit.py --runs runs.tsv --out <new folder> [--limit N]
"""

import os
import sys
import csv
import gzip
import json
import time
import zipfile
import argparse
import subprocess

import yaml

sys.path.append('.')
import src  # noqa: F401  — initializes path entries like gui_plot_results does

from utils import parseYaml
from utils.predictions_io import predictions_path, read_predictions_bytes, predictions_md5
from utils.coco_eval import read_sidecar, SIDECAR
from config import repo_path, home, yolo_output_path, yolo_output_path_2, yolo_output_path_bridges

RUNS_ROOTS = [str(p) for p in (yolo_output_path, yolo_output_path_2, yolo_output_path_bridges) if p]
HOME = str(home)
REPO = str(repo_path)
VALIDATION_KEYS = ('val_protocol', 'val_protocol_args', 'val_epoch', 'dataset_tag', 'rgb_equalization',
                   'thermal_equalization', 'distortion_correct', 'fusion_metadata', 'n_images')


def load_results(path):
    """results.yaml of a validation (several MB): same content as parseYaml, with the C loader when available."""
    loader = getattr(yaml, 'CSafeLoader', yaml.SafeLoader)
    with open(path) as f:
        return yaml.load(f, Loader=loader) or {}


def relative_to_runs(path):
    """'runs/detect/<rel>' for a path under one of the runs roots."""
    path = os.path.abspath(path)
    for root in RUNS_ROOTS:
        root = os.path.abspath(root)
        if path == root or path.startswith(root + os.sep):
            return os.path.join('runs/detect', os.path.relpath(path, root))
    raise ValueError(f'{path} is not under a runs root ({RUNS_ROOTS})')


def clean_path(value):
    """Rewrite an absolute path so that the export carries no machine-specific locations."""
    if not isinstance(value, str) or not value.startswith('/'):
        return value
    try:
        return relative_to_runs(value)
    except ValueError:
        pass
    repo = os.path.abspath(REPO)
    if value == repo or value.startswith(repo + os.sep):
        return os.path.join('yolo_test_utils', os.path.relpath(value, repo))
    if value.startswith(HOME + os.sep):
        return os.path.join('~', os.path.basename(value))
    return os.path.basename(value)


def clean(obj):
    if isinstance(obj, dict):
        return {k: clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in obj]
    return clean_path(obj)


def training_folder(val_folder):
    """Nearest folder, from the validation folder upwards, that holds the args.yaml of a training."""
    folder = os.path.abspath(val_folder)
    roots = {os.path.abspath(r) for r in RUNS_ROOTS}
    while folder not in roots and folder != os.sep:
        if os.path.isfile(os.path.join(folder, 'args.yaml')):
            return folder
        folder = os.path.dirname(folder)
    raise FileNotFoundError(f'no args.yaml above {val_folder}')


def read_curves(path):
    """results.csv of a training -> (columns, rows); the file pads its fields with spaces."""
    with open(path, newline='') as f:
        table = [[c.strip() for c in row] for row in csv.reader(f) if row]
    columns, rows = table[0], []
    for row in table[1:]:
        rows.append([int(v) if c == 'epoch' else float(v) for c, v in zip(columns, row)])
    return columns, rows


def require(path, what, run):
    if not path or not os.path.isfile(path):
        raise FileNotFoundError(f'{run}: missing {what} ({path})')
    return path


def repo_version():
    def git(*a):
        return subprocess.run(['git', *a], cwd=REPO, capture_output=True, text=True).stdout.strip()
    return {'commit': git('rev-parse', 'HEAD'), 'branch': git('rev-parse', '--abbrev-ref', 'HEAD'),
            'describe': git('describe', '--always', '--dirty')}


def main():
    ap = argparse.ArgumentParser(description='Export the per-run files of a list of runs for a data deposit.')
    ap.add_argument('--runs', required=True, help='tab-separated list of runs (columns group, rep, results)')
    ap.add_argument('--out', required=True, help='output folder (must not exist)')
    ap.add_argument('--limit', type=int, default=None, help='export only the first N runs (trial)')
    a = ap.parse_args()

    with open(a.runs, newline='') as f:
        runs = list(csv.DictReader(f, delimiter='\t'))
    for col in ('group', 'rep', 'results'):
        if runs and col not in runs[0]:
            sys.exit(f'{a.runs}: column {col!r} missing')
    keys = [(r['group'], r['rep']) for r in runs]
    if len(set(keys)) != len(keys):
        sys.exit(f'{a.runs}: repeated (group, rep)')
    if a.limit:
        runs = runs[:a.limit]

    os.makedirs(a.out)                       # fails if it exists: never overwrites an export
    zips, manifest, t0 = {}, [], time.time()
    with gzip.open(os.path.join(a.out, 'configs.jsonl.gz'), 'wt') as f_cfg, \
         gzip.open(os.path.join(a.out, 'curves.jsonl.gz'), 'wt') as f_cur, \
         open(os.path.join(a.out, 'coco_eval.jsonl'), 'w') as f_coco:
        for i, r in enumerate(runs, 1):
            run = f"{r['group']}/{r['rep']}"
            val = os.path.dirname(require(r['results'], 'results.yaml', run))
            train = training_folder(val)
            args = parseYaml(require(os.path.join(train, 'args.yaml'), 'args.yaml', run))
            opts = parseYaml(require(os.path.join(train, 'run_opts.yaml'), 'run_opts.yaml', run))
            res = load_results(r['results'])
            columns, rows = read_curves(require(os.path.join(train, 'results.csv'), 'results.csv', run))
            sidecar = read_sidecar(val)
            if sidecar is None:
                raise FileNotFoundError(f'{run}: missing {SIDECAR} in {val}')
            pred = require(predictions_path(val), 'predictions', run)
            md5 = predictions_md5(val)
            if md5 != sidecar.get('predictions_md5'):
                raise ValueError(f'{run}: predictions md5 {md5} != {SIDECAR} {sidecar.get("predictions_md5")}')

            ident = {'group': r['group'], 'rep': r['rep']}
            f_cfg.write(json.dumps({**ident, 'train_folder': relative_to_runs(train),
                                    'val_folder': relative_to_runs(val), 'args': clean(args),
                                    'run_opts': clean(opts),
                                    'validation': clean({k: res[k] for k in VALIDATION_KEYS if k in res})}) + '\n')
            f_cur.write(json.dumps({**ident, 'columns': columns, 'rows': rows}) + '\n')
            f_coco.write(json.dumps({**ident, **sidecar}) + '\n')

            bundle = r.get('bundle') or 'predictions'
            if bundle not in zips:
                zips[bundle] = zipfile.ZipFile(os.path.join(a.out, f'predictions_{bundle}.zip'), 'w',
                                               zipfile.ZIP_STORED, allowZip64=True)
            member = f"{r['group']}/{r['rep']}.json.gz"
            if pred.endswith('.gz'):
                with open(pred, 'rb') as g:
                    data = g.read()
            else:                            # same JSON bytes, compressed here (fixed header time)
                data = gzip.compress(read_predictions_bytes(val), mtime=0)
            info = zipfile.ZipInfo(member, date_time=time.localtime(os.path.getmtime(pred))[:6])
            zips[bundle].writestr(info, data)
            manifest.append({**ident, 'bundle': bundle, 'member': member,
                             'train_folder': relative_to_runs(train), 'val_folder': relative_to_runs(val),
                             'predictions_md5': md5, 'n_predictions': sidecar.get('n_predictions', ''),
                             'epochs_logged': len(rows)})
            if i % 100 == 0 or i == len(runs):
                print(f'{i}/{len(runs)} runs ({time.time() - t0:.0f} s)', flush=True)
    for z in zips.values():
        z.close()

    with open(os.path.join(a.out, 'manifest.tsv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(manifest[0]), delimiter='\t')
        w.writeheader()
        w.writerows(manifest)
    with open(os.path.join(a.out, 'export_info.json'), 'w') as f:
        json.dump({'script': 'src/export_runs_deposit.py', 'repository': repo_version(),
                   'created': time.strftime('%Y-%m-%d %H:%M:%S'), 'command': ' '.join(sys.argv),
                   'runs': len(manifest), 'bundles': {b: sum(m['bundle'] == b for m in manifest) for b in zips}},
                  f, indent=1)
    print('wrote', a.out, len(manifest), 'runs')


if __name__ == '__main__':
    main()
