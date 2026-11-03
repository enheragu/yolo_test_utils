#!/usr/bin/env python3
# encoding: utf-8
"""
Standard COCO evaluation (utils/coco_eval.py) of every validation the GUI uses, in two explicit steps.

1. Stage: each entry found by the GUI loader (plain training runs -> their final validation; npzfix re-runs that
   replace it; tagged re-validations) is evaluated from the predictions.json of that same folder; the result is
   written ONLY under <stage_dir>/<absolute folder path>/coco_eval.json, plus a TSV report. Entries whose test set
   has no ground truth, without predictions or with an error are listed and skipped. Where the folder keeps the
   per-detection data of its validation (data_store), the AP50 obtained from it with the same interpolation is
   reported as an independent check (ground truth, image ids).
2. Apply (after reviewing the report): every staged result is copied next to its predictions.json, only if the
   predictions are still the evaluated ones (md5) and no coco_eval.json exists there; nothing is overwritten.

Usage (from the repository root):
    python src/coco_eval_validations.py stage --report <out.tsv> --stage_dir <dir> [--workers N]
    python src/coco_eval_validations.py apply --report <out.tsv> --stage_dir <dir>
"""

import os
import sys
import json
import hashlib
import argparse
from collections import Counter
from multiprocessing import Pool

sys.path.append('.')
import src  # noqa: F401  — initializes path entries like gui_plot_results does

from utils import parseYaml
from utils.coco_eval import SIDECAR, evaluate, ap50_from_store, is_zero_validation
from config import yolo_output_path, yolo_output_path_2
from GUI.dataset_manager import find_results_file

COLS = ['key', 'folder', 'status', 'gt_set', 'n_pred', 'yolo_AP50', 'AP50', 'AP50-95', 'AP50_maxdets300',
        'AP50_store', 'diff_store']


def stage_one(task):
    key, folder, results_file, stage_dir = task
    row = dict.fromkeys(COLS, '')
    row.update(key=key, folder=folder)
    try:
        d = parseYaml(results_file) or {}
        vals = sorted((k for k in d if k.startswith('validation_')), key=lambda k: int(k.split('_')[1]))
        if not vals:
            row['status'] = 'no_validation'
            return row
        allm = d[vals[-1]]['data']['all']
        row['yolo_AP50'] = allm.get('mAP50')
        result = evaluate(folder, allm.get('Images'), allm.get('Instances'), zero_validation=is_zero_validation(allm))
        if result is None:
            has_pred = os.path.exists(os.path.join(folder, 'predictions.json'))
            row['status'] = 'no_ground_truth' if has_pred else 'no_predictions'
            return row
        row.update(gt_set=result['gt_set'], n_pred=result['n_predictions'],
                   **{k: round(result[k], 6) for k in ('AP50', 'AP50-95', 'AP50_maxdets300')})
        prs = sorted((k for k in d if k.startswith('pr_data_')), key=lambda k: int(k.split('_')[2]))
        store = next(iter(((d[prs[-1]] if prs else {}).get('data_store') or {}).values()), None)
        if store is not None and len(store.get('conf', [])):
            s = ap50_from_store(store)
            row.update(AP50_store=round(s, 6), diff_store=round(result['AP50'] - s, 6))
        staged = os.path.join(stage_dir, folder.lstrip('/'), SIDECAR)
        os.makedirs(os.path.dirname(staged), exist_ok=True)
        with open(staged, 'w') as f:            # review area only; the run folders are not touched here
            json.dump(result, f, indent=1)
        row['status'] = 'staged'
    except Exception as ex:  # reported, never hides a folder
        row['status'] = f'error: {type(ex).__name__}: {ex}'[:200]
    return row


def stage(args):
    info = find_results_file([yolo_output_path, yolo_output_path_2])
    only = {l.strip() for l in open(args.folders)} if args.folders else set()
    tasks, seen = [], set()
    for key, i in info.items():
        results_file = i.get('val_override_path') or i['path']
        folder = os.path.dirname(results_file)
        if args.folders and folder not in only:
            continue
        if folder not in seen:
            seen.add(folder)
            tasks.append((key, folder, results_file, args.stage_dir))
    with Pool(args.workers) as pool:
        rows = pool.map(stage_one, tasks, chunksize=4)
    with open(args.report, 'w') as f:
        f.write('\t'.join(COLS) + '\n' + ''.join('\t'.join(str(r[c]) for c in COLS) + '\n' for r in rows))
    diffs = [abs(r['diff_store']) for r in rows if r['diff_store'] != '']
    md = [abs(r['AP50'] - r['AP50_maxdets300']) for r in rows if r['AP50'] != '']
    print(f"{len(rows)} folders: {dict(Counter(r['status'].split(':')[0] for r in rows))}")
    print(f"|AP50 coco - AP50 from stored detections| max {max(diffs, default=0):.4f} over {len(diffs)}; "
          f"|AP50 maxDets 100 - 300| max {max(md, default=0):.4f} over {len(md)}")


def apply(args):
    rows = []
    for root, _, files in os.walk(args.stage_dir):
        if SIDECAR not in files:
            continue
        result = json.load(open(os.path.join(root, SIDECAR)))
        folder = '/' + os.path.relpath(root, args.stage_dir)
        target = os.path.join(folder, SIDECAR)
        pred_file = os.path.join(folder, 'predictions.json')
        md5 = hashlib.md5(open(pred_file, 'rb').read()).hexdigest() if os.path.exists(pred_file) else None
        if md5 != result['predictions_md5']:
            status = 'predictions_changed'
        elif os.path.exists(target):
            old = json.load(open(target))
            status = 'exists_same' if old.get('predictions_md5') == md5 and old.get('AP50') == result['AP50'] \
                else 'exists_CONFLICT'
        else:
            with open(target, 'x') as f:        # 'x': never overwrites
                json.dump(result, f, indent=1)
            status = 'written'
        rows.append((folder, status))
    with open(args.report, 'w') as f:
        f.write('folder\tstatus\n' + ''.join(f'{a}\t{b}\n' for a, b in rows))
    print(f'{len(rows)} staged results: {dict(Counter(s for _, s in rows))}')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('step', choices=['stage', 'apply'])
    parser.add_argument('--report', required=True, help='TSV report to write')
    parser.add_argument('--stage_dir', required=True, help='Review area for the results')
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--folders', help='stage only these folders (one absolute path per line)')
    args = parser.parse_args()
    stage(args) if args.step == 'stage' else apply(args)


if __name__ == '__main__':
    main()
