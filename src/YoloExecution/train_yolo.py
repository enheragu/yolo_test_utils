#!/usr/bin/env python3
# encoding: utf-8

"""
    Encapsulates YOLO training funtionality with custom dataset and logging handling
"""
import os
import re

import random
from pathlib import Path
import glob
from datetime import datetime

from yolo.utils import DEFAULT_CFG
import yolo.v8.detect as yolo_detc
from yolo.cfg import get_cfg
from ultralytics import YOLO


from utils import parseYaml, dumpYaml, log, bcolors
from utils.plot_backpropagation import generateBackpropagationGraph

from Dataset import dataset_config_path
from Dataset.constants import get_fusion_method_metadata
from Dataset.constants import dataset_options

from compress_label_folder import compress_output_labels


def set_seed(seed=42):
    import numpy as np
    import random
    import torch
    
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    return seed


def _opts_to_plain_dict(opts):
    """Serialize argparse.Namespace-like options without Python object YAML tags."""
    if isinstance(opts, dict):
        return dict(opts)
    if hasattr(opts, '__dict__'):
        return dict(vars(opts))
    return opts


def TestTrainYolo(dataset, yolo_model, path_name, opts, log_file_path, option):
    start_time = datetime.now()


    log("-------------------------------------")
    log(f"[{yolo_model}] - Train based on {dataset} dataset:")
    data = parseYaml(dataset)
    log(f"\t · Train datasets: {data['train']} \n\t · Validation datasets: {data['val']} \n\t · Test datasets: {data['test']}")
    
    yaml_data = {'n_images': {}}
    for model_option in ('train', 'test', 'val'):
        images_png = 0
        images_npy = 0
        if data[model_option]:
            for dataset_list in data[model_option]:
                data_path = f"{data['path']}/{dataset_list}/images"
                # EEHA: count each image once by stem. cache='disk' leaves X.npy next to X.png (not an extra image) and
                # LLVIP visible/lwir are .jpg, which the old png/npy/npz-only count reported as 0.
                _files = [f for f in os.listdir(data_path) if os.path.splitext(f)[1].lower() in ('.png', '.jpg', '.jpeg', '.npy', '.npz')] if os.path.isdir(data_path) else []
                _img_stems = {os.path.splitext(f)[0] for f in _files if not f.lower().endswith('.npy')}
                images_png += len({os.path.splitext(f)[0] for f in _files if f.lower().endswith(('.png', '.jpg', '.jpeg'))})
                images_npy += len({os.path.splitext(f)[0] for f in _files if f.lower().endswith('.npz') or (f.lower().endswith('.npy') and os.path.splitext(f)[0] not in _img_stems)})
            if images_png:
                log(f"[{yolo_model}] - {model_option.title()} with {images_png} png images")
            if images_npy:
                log(f"[{yolo_model}] - {model_option.title()} with {images_npy} npy images")
            
            yaml_data['n_images'][model_option] = images_png + images_npy
    

    args = {}
    args['mode'] = 'train'
    args['name'] = path_name
    args['data'] = dataset
    args['model'] = yolo_model if ".yaml" not in yolo_model else f"{dataset_config_path}/{yolo_model}"  # If its a yaml check in configuration path
    # args['imgsz'] = 32
    args['epochs'] = 500
    args['batch'] = opts.batch
    args['save'] = True
    # args['save_period'] = 2
    args['save_json'] = True
    # args['save_hybrid'] = True

    args['save_txt'] = False  ## EEHA disk: detected-label .txt are redundant with predictions.json; skip writing+compressing them
    args['verbose'] = True
    args['save_conf'] = True
    args['iou'] = 0.5
    args['patience'] = 10
    args['deterministic'] = opts.deterministic

    args['device'] = opts.device

    # Cache mode: .npz/.npy always need disk. For the rest (PNG fusions) 'ram' is faster BUT caches
    # tens of GB of decoded images; on low-RAM machines (5080 = 31 GB) that does not fit alongside the
    # training process -> OOM (kernel kills a worker, training hangs/dies). So pick by machine RAM:
    # 'ram' only where there is plenty (4090 = 125 GB), else 'disk' (caches .npy on disk, low RAM;
    # disk is large and the base.py read-retry covers transient reads). Threshold 64 GB splits them.
    ext = dataset_options.get(option, {}).get('extension', '')
    if ext in ['.npz', '.npy']:
        log(f"Option '{option}' uses extension '{ext}', cache set to 'disk'.")
        args['cache'] = 'disk'
    else:
        _ram_gb = os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES') / (1024 ** 3)
        args['cache'] = 'ram' if _ram_gb >= 64 else 'disk'
        log(f"Option '{option}' (ext '{ext}'): {_ram_gb:.0f} GB RAM -> cache set to '{args['cache']}'.")

    args['pretrained'] = opts.pretrained
    args['resume'] = opts.resume
    requested_seed = random.SystemRandom().randint(0, 2**31 - 1)  # unique per run, OS entropy (was random.randint(0,300): tiny range + global-state reuse caused seed collisions)
    args['seed'] = set_seed(requested_seed)
    # yaml_data['seed'] is recorded AFTER the trainer is built (see below). On a resume, check_resume()
    # replaces trainer.args with the checkpoint's args, so the ORIGINAL seed must be logged, not this
    # fresh one. set_seed above still runs; the trainer re-seeds from its own (restored) seed.
                
    yaml_data['pretrained'] = opts.pretrained
    yaml_data['dataset_tag'] = opts.dformat
    yaml_data['thermal_equalization'] = opts.thermal_eq
    yaml_data['rgb_equalization'] = opts.rgb_eq
    # bool = flujo clásico; tag str (p.ej. 'dist75') = desalineamiento inyectado en LLVIP
    # (HANDOFF_llvip_distortion_campaign.md). El dataset se borra; el results.yaml queda.
    yaml_data['distortion_correct'] = getattr(opts, 'distortion_correct', True)
    yaml_data['resume'] = opts.resume

    fusion_meta = get_fusion_method_metadata(option)
    yaml_data['fusion_metadata'] = {}
    yaml_data['fusion_metadata']['method'] = fusion_meta['method']
    yaml_data['fusion_metadata']['method_version'] = fusion_meta['version']
    yaml_data['fusion_metadata']['method_symbol'] = fusion_meta['merge_symbol']
    yaml_data['fusion_metadata']['method_module'] = fusion_meta['merge_module']

    yaml_data['output_log_file'] = log_file_path
    
    trainer = yolo_detc.DetectionTrainer(overrides=args)
    # Seed actually used by training: on resume, check_resume() restored trainer.args from the
    # checkpoint, so this is the ORIGINAL seed; on a normal run it equals requested_seed above.
    yaml_data['seed'] = getattr(trainer.args, 'seed', requested_seed)
    # Explicit, greppable marker for crash-resumed runs (opts.resume is the last.pt path on resume,
    # False otherwise). The 'resume' field above keeps the exact checkpoint path for provenance.
    yaml_data['resumed'] = bool(opts.resume)
    try:
        trainer.train()
        yaml_data['resumed_from_epoch'] = getattr(trainer, 'start_epoch', 0)  # 0 = fresh run; >0 = continued from that epoch
        results_path = Path(trainer.save_dir) / f'results.yaml'
        existing = parseYaml(results_path) or {}
        existing.update(yaml_data)
        dumpYaml(results_path, existing)
        run_opts_data = _opts_to_plain_dict(opts)
        dumpYaml(Path(trainer.save_dir) / f'run_opts.yaml', run_opts_data, 'w')

    except Exception as e:
        log(f'Exception caught: {e}')
        raise e
    
    try:
        model_filtered_path = re.sub(r'(\d+)([nslmx])(.+)?$', r'\1\3', str(f"{dataset_config_path}/{yolo_model}"))  # i.e. yolov8x.yaml -> yolov8.yaml
        generateBackpropagationGraph(trainer.save_dir/'gradients/raw_data', model_filtered_path)
    except Exception as e:
        log(f'Exception caught while generating backpropagation graph: {e}', bcolors.ERROR)
        log(f'Check if the model {yolo_model} is compatible with backpropagation graph generation', bcolors.ERROR)

    log(f"Training and validation of model for {dataset} took {datetime.now() - start_time} (h/min/s)")
    compress_output_labels(trainer.save_dir)
    log("-------------------------------------")



if __name__ == '__main__':
    pass
    # condition_list, option_list, model_list, device, cache, pretrained, _ = handleArguments()
    # TestTrainYolo(condition_list, option_list, model_list, device, cache, pretrained)