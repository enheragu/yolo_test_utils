#!/usr/bin/env python3
# encoding: utf-8

import os 
from pathlib import Path
import glob
from datetime import datetime

from yolo.utils import DEFAULT_CFG
import yolo.v8.detect as yolo_detc
from yolo.cfg import get_cfg
from ultralytics import YOLO


from utils import parseYaml, dumpYaml, log, bcolors
from Dataset.constants import get_fusion_method_metadata


def _opts_to_plain_dict(opts):
    """Serialize argparse.Namespace-like options without Python object YAML tags."""
    if isinstance(opts, dict):
        return dict(opts)
    if hasattr(opts, '__dict__'):
        return dict(vars(opts))
    return opts


def _wrap_validator_with_ablation(validator, mode):
    """Ablate one input modality in every val batch (modality-reliance probe).

    Wraps ``validator.preprocess`` so that, after the standard preprocessing,
    the selected channels are replaced by their per-image spatial mean:
    spatial information is removed while first-order statistics stay roughly
    in-distribution (kinder to BatchNorm than zeroing).  Only defined for
    4-channel inputs ([B, G, R, T]): ``thermal`` ablates ch 3, ``visible``
    ablates ch 0-2.  3-channel fused inputs cannot be ablated here (the
    fusion is baked into the image) — fails loudly on the first batch.
    """
    channels = {"thermal": [3], "visible": [0, 1, 2]}[mode]
    orig_preprocess = validator.preprocess

    def preprocess(batch):
        batch = orig_preprocess(batch)
        img = batch["img"]
        if img.ndim != 4 or img.shape[1] != 4:
            raise RuntimeError(
                f"--ablate {mode} requires 4-channel input images, got shape "
                f"{tuple(img.shape)}. Image-fusion (3ch) models cannot be "
                f"ablated at validation time.")
        for c in channels:
            img[:, c] = img[:, c].mean(dim=(-2, -1), keepdim=True)
        return batch

    validator.preprocess = preprocess


def TestValidateYolo(dataset, yolo_model, path_name, opts, log_file_path, option):
    start_time = datetime.now()

    if not path_name or str(path_name) == 'None':
        # Re-validation flows may not provide a name; without this guard the
        # results.yaml gets validation_best.name = 'None' and the GUI can no
        # longer parse the day/night condition. Derive it from the run folder.
        import os as _os
        model_str = str(yolo_model)
        if 'weights' in model_str:
            path_name = _os.path.basename(_os.path.dirname(_os.path.dirname(model_str)))
            log(f"[{yolo_model}] - No run name provided; derived '{path_name}' from model path")

    log("-------------------------------------")
    log(f"[{yolo_model}] - Check {dataset} dataset")
    data = parseYaml(dataset)
    log(f"[{yolo_model}] - Validation datasets: {data['val']}")      
    
    images_png = 0
    images_npy = 0
    yaml_data = {'n_images': {}}
    for val_dataset in data['val']:
        data_path = f"{data['path']}/{val_dataset}/images"
        # EEHA: count each image once by stem. cache='disk' leaves X.npy next to X.png (not an extra image) and
        # LLVIP visible/lwir are .jpg, which the old png/npy/npz-only count reported as 0.
        _files = [f for f in os.listdir(data_path) if os.path.splitext(f)[1].lower() in ('.png', '.jpg', '.jpeg', '.npy', '.npz')] if os.path.isdir(data_path) else []
        _img_stems = {os.path.splitext(f)[0] for f in _files if not f.lower().endswith('.npy')}
        images_png += len({os.path.splitext(f)[0] for f in _files if f.lower().endswith(('.png', '.jpg', '.jpeg'))})
        images_npy += len({os.path.splitext(f)[0] for f in _files if f.lower().endswith('.npz') or (f.lower().endswith('.npy') and os.path.splitext(f)[0] not in _img_stems)})
    if images_png:
        log(f"[{yolo_model}] - Validation with {images_png} png images")
    if images_npy:
        log(f"[{yolo_model}] - Validation with {images_npy} npy images")            

    yaml_data['n_images']['val'] = images_png + images_npy
    yaml_data['dataset_tag'] = opts.dformat
    yaml_data['thermal_equalization'] = opts.thermal_eq
    yaml_data['rgb_equalization'] = opts.rgb_eq
    # bool = flujo clásico; tag str (p.ej. 'dist75') = desalineamiento inyectado en LLVIP
    # (HANDOFF_llvip_distortion_campaign.md). El dataset se borra; el results.yaml queda.
    yaml_data['distortion_correct'] = getattr(opts, 'distortion_correct', True)

    fusion_meta = get_fusion_method_metadata(option)
    yaml_data['fusion_metadata'] = {}
    yaml_data['fusion_metadata']['method'] = fusion_meta['method']
    yaml_data['fusion_metadata']['method_version'] = fusion_meta['version']
    yaml_data['fusion_metadata']['method_symbol'] = fusion_meta['merge_symbol']
    yaml_data['fusion_metadata']['method_module'] = fusion_meta['merge_module']

    args = {} 
    # args['project'] = 'detection'
    args['mode'] = 'val'
    args['name'] = path_name
    args['model'] = yolo_model
    args['data'] = dataset
    # args['imgsz'] = 640
    args['save'] = True
    args['save_txt'] = True
    args['verbose'] = True
    args['save_conf'] = True
    args['save_json'] = True
    args['device'] = opts.device
    # args['save_hybrid'] = True -> PROBLEMS WITH TENSOR SIZE

    # Lean output for re-validation / cross-eval (when --result-tag is set): the saved label .txt are
    # redundant with predictions.json (reconstruct_results.py reads the json), so skip them. Plots stay
    # ON because the val_batch mosaics are NOT regenerable once the dataset npz are deleted; the curve
    # PNGs (which ARE reconstructible from pr_data in results.yaml) are pruned later by a post-backup cleanup.
    if getattr(opts, 'result_tag', None):
        args['save_txt'] = False

    yaml_data['output_log_file'] = log_file_path

    # EEHA (2026-10-23): optional training-protocol validation (--val-protocol train). Reproduces the validation
    # the trainer runs, which writes validation_0 of every training run: the run's own args.yaml plus batch x2,
    # rectangular batches and FP16. Verified to reproduce validation_0 exactly (07 audit, validation §9).
    # Default ('default') leaves args untouched.
    val_protocol = getattr(opts, 'val_protocol', 'default') or 'default'
    yaml_data['val_protocol'] = val_protocol
    if val_protocol == 'train':
        train_args_path = os.path.join(os.path.dirname(os.path.dirname(str(yolo_model))), 'args.yaml')
        train_args = parseYaml(train_args_path)
        if not train_args or 'batch' not in train_args:
            raise RuntimeError(f"[{yolo_model}] --val-protocol train needs the run's args.yaml: {train_args_path}")
        for key in ('imgsz', 'conf', 'iou', 'max_det', 'single_cls', 'agnostic_nms', 'augment', 'workers', 'classes', 'dnn'):
            if key in train_args:
                args[key] = train_args[key]
        args['batch'] = 2 * int(train_args['batch'])
        args['rect'] = True
        args['half'] = True
        yaml_data['val_protocol_args'] = {k: args[k] for k in ('iou', 'batch', 'rect', 'half', 'imgsz', 'conf', 'max_det')
                                          if k in args}
        yaml_data['val_protocol_args']['train_args'] = train_args_path
        log(f"[{yolo_model}] - Training-protocol validation: {yaml_data['val_protocol_args']}")

    args = get_cfg(cfg=DEFAULT_CFG, overrides=args)
    # opt = yolo_detc.parse_opt()
    # log(DEFAULT_CFG)
    # yolo_detc.val()
    validator = yolo_detc.DetectionValidator(args=args)
    ablate = getattr(opts, 'ablate', None)
    if ablate:
        log(f"[{yolo_model}] - ABLATION VAL: replacing '{ablate}' channel(s) "
            f"with per-image mean (modality-reliance probe)")
        _wrap_validator_with_ablation(validator, ablate)
        yaml_data['ablation'] = ablate
    validator(model=args.model)

    results_path = Path(validator.save_dir) / f'results.yaml'
    existing = parseYaml(results_path) or {}
    existing.update(yaml_data)
    dumpYaml(results_path, existing)
    run_opts_data = _opts_to_plain_dict(opts)
    dumpYaml(Path(validator.save_dir) / f'run_opts.yaml', run_opts_data, 'w')

    log(f"[{yolo_model}] - Dataset processing took {datetime.now() - start_time} (h/min/s)")
    log("-------------------------------------")
           

if __name__ == '__main__':
    pass
    # condition_list, option_list, model_list, device, cache, pretrained, _ = handleArguments()
    # TestValidateYolo(condition_list, option_list, model_list, device, cache, pretrained)