#!/usr/bin/env python3
# encoding: utf-8
"""
Standard COCO evaluation (pycocotools) of a validation from the predictions.json it saved.

The ground truth of every test set of the series is a COCO JSON in COCO_GT_PATH (<set>.json, built once from the
YOLO test labels, see the README there). The set of a validation is the one whose number of images and annotations
equals the validation's Images and Instances. Metrics for area 'all' with maxDets 100 (the COCO default): AP50,
AP75 and AP50-95, averaged over COCOeval's precision table as COCOeval.summarize does, plus AP50 with maxDets 300
(the validations' max_det) for audit. Unlike the AP of the YOLO validator, the precision-recall curve is not
extended beyond the highest recall reached. The result is kept next to the predictions in coco_eval.json, which is
never overwritten.
"""

import os
import io
import json
import time
import hashlib
import contextlib

import numpy as np

from config.paths import home

COCO_GT_PATH = os.getenv('EEHA_COCO_GT', os.path.join(home, 'eeha', 'coco_gt'))
SIDECAR = 'coco_eval.json'
EVALUATOR = 'pycocotools COCOeval bbox, area all, maxDets 100'
_X101 = np.linspace(0, 1, 101)
_GT = {}
_SETS = {}


def gt_sets(gt_dir=COCO_GT_PATH):
    """{(images, annotations): set name} for every <set>.json of gt_dir."""
    if gt_dir not in _SETS:
        sets = {}
        for f in sorted(os.listdir(gt_dir)) if os.path.isdir(gt_dir) else []:
            if f.endswith('.json'):
                d = json.load(open(os.path.join(gt_dir, f)))
                sets[(len(d['images']), len(d['annotations']))] = f[:-5]
        _SETS[gt_dir] = sets
    return _SETS[gt_dir]


def ground_truth(name, gt_dir=COCO_GT_PATH):
    from pycocotools.coco import COCO
    if (gt_dir, name) not in _GT:
        gt = COCO()
        gt.dataset = json.load(open(os.path.join(gt_dir, f'{name}.json')))
        with contextlib.redirect_stdout(io.StringIO()):
            gt.createIndex()
        _GT[(gt_dir, name)] = gt
    return _GT[(gt_dir, name)]


def coco_metrics(gt, preds):
    """AP50, AP75, AP50-95 (area all, maxDets 100) and AP50 with maxDets 300 from COCOeval's precision table."""
    from pycocotools.cocoeval import COCOeval
    if not preds:
        return {'AP50': 0.0, 'AP75': 0.0, 'AP50-95': 0.0, 'AP50_maxdets300': 0.0}
    with contextlib.redirect_stdout(io.StringIO()):
        e = COCOeval(gt, gt.loadRes(preds), 'bbox')
        e.params.areaRng, e.params.areaRngLbl = [e.params.areaRng[0]], ['all']   # only area 'all' is reported
        e.params.maxDets = [100, 300]
        e.evaluate()
        e.accumulate()
    p = e.eval['precision']                      # [T iou, R recall, K class, A area, M maxDets]; -1 = undefined
    mean = lambda x: float(np.mean(x[x > -1])) if np.any(x > -1) else 0.0
    return {'AP50': mean(p[0, :, :, 0, 0]), 'AP75': mean(p[5, :, :, 0, 0]), 'AP50-95': mean(p[:, :, :, 0, 0]),
            'AP50_maxdets300': mean(p[0, :, :, 0, 1])}


def ap50_from_store(store):
    """AP50 from the per-detection data a validation stores (data_store), with the COCO interpolation (no
    extension beyond the highest recall reached): an independent check of ground truth and image ids."""
    conf, tp = np.asarray(store['conf'], dtype=float), np.asarray(store['tp'], dtype=float)
    o = np.argsort(-conf, kind='stable')
    tpc, fpc = np.cumsum(tp[o]), np.cumsum(1.0 - tp[o])
    rec = tpc / max(float(store['number_labels']), 1e-16)
    pre = np.flip(np.maximum.accumulate(np.flip(tpc / np.maximum(tpc + fpc, 1e-16))))
    idx = np.searchsorted(rec, _X101, side='left')
    return float(np.mean(np.where(idx < rec.size, pre[np.minimum(idx, rec.size - 1)], 0.0)))


def evaluate(folder, images, instances, gt_dir=COCO_GT_PATH, zero_validation=False):
    """COCO result of the validation stored in folder, or None if its test set has no ground truth here or the
    folder has no predictions.json. The YOLO validator saves no predictions.json when there is no detection at
    all: with zero_validation (a complete validation with every metric at exactly 0) the result is then 0."""
    name = gt_sets(gt_dir).get((images, instances))
    pred_file = os.path.join(folder, 'predictions.json')
    if name is None:
        return None
    if not os.path.exists(pred_file):
        if not zero_validation:
            return None
        return {'evaluator': EVALUATOR, 'gt_set': name, 'gt_images': images, 'gt_instances': instances,
                'predictions_md5': None, 'n_predictions': 0, 'AP50': 0.0, 'AP75': 0.0, 'AP50-95': 0.0,
                'AP50_maxdets300': 0.0, 'note': 'no predictions saved: validation without detections',
                'created': time.strftime('%Y-%m-%d %H:%M:%S')}
    raw = open(pred_file, 'rb').read()
    preds = json.loads(raw)
    return {'evaluator': EVALUATOR, 'gt_set': name, 'gt_images': images, 'gt_instances': instances,
            'predictions_md5': hashlib.md5(raw).hexdigest(), 'n_predictions': len(preds),
            **coco_metrics(ground_truth(name, gt_dir), preds), 'created': time.strftime('%Y-%m-%d %H:%M:%S')}


def read_sidecar(folder):
    path = os.path.join(folder, SIDECAR)
    return json.load(open(path)) if os.path.exists(path) else None


def write_sidecar(folder, result):
    with open(os.path.join(folder, SIDECAR), 'x') as f:     # 'x': never overwrites
        json.dump(result, f, indent=1)


def coco_eval_for(folder, images, instances, write=True, zero_validation=False):
    """The COCO result of a validation: its coco_eval.json when that file was obtained for this test set (same
    images and annotations) from the same predictions (md5); otherwise evaluated now. A new result is written only
    when the folder has no coco_eval.json and write is set. None when it cannot be evaluated (no ground truth or
    no predictions)."""
    result = read_sidecar(folder)
    pred_file = os.path.join(folder, 'predictions.json')
    if result is not None and (result.get('gt_images'), result.get('gt_instances')) == (images, instances):
        md5 = hashlib.md5(open(pred_file, 'rb').read()).hexdigest() if os.path.exists(pred_file) else None
        if md5 == result.get('predictions_md5'):
            return result
    fresh = evaluate(folder, images, instances, zero_validation=zero_validation)
    if fresh is not None and result is None and write:
        try:
            write_sidecar(folder, fresh)
        except FileExistsError:                                 # written meanwhile by another process
            pass
    return fresh


def is_zero_validation(metrics):
    """A complete validation (images and instances present) with every detection metric at exactly 0."""
    return (metrics.get('Images') or 0) > 0 and (metrics.get('Instances') or 0) > 0 and \
        all(metrics.get(k) == 0 for k in ('mAP50', 'mAP50-95', 'mP', 'mR'))
