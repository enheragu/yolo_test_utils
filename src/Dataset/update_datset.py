#!/usr/bin/env python3
# encoding: utf-8

"""
    Checks that dataset exists with all options needed. If not downloads Kaist, prepares YOLO annotated version 
    (see kaist_to_yolo_annotations.py) and extras (see rgb_thermal_mix.py)
"""

import os

from argparse import ArgumentParser
from pathlib import Path
import requests
import xtarfile as tarfile
from tqdm import tqdm
from clint.textui import progress
import shutil

if __name__ == "__main__":
    import sys
    sys.path.append('./src')
    sys.path.append('./src/Dataset')

from utils import FileLock
from utils import log, bcolors, parseYaml, dumpYaml, getTimetagNow, updateSymlink
from Dataset.constants import dataset_options_keys, dataset_keys, kaist_path, kaist_yolo_dataset_path, llvip_yolo_dataset_path, llvip_path, repo_path
from Dataset.constants import dataset_options, dataset_generated_cache, images_folder_name, lwir_folder_name, set_matches_conditions
from Dataset.KAIST.kaist_to_yolo_annotations import kaistToYolo
from Dataset.LLVIP.llvip_to_yolo_annotations import llvipToYolo
from Dataset.rgb_thermal_mix import make_dataset

def getKaistData():
    filename="kaist-cvpr15.tar.gz"
    url="https://onedrive.live.com/download?cid=1570430EADF56512&resid=1570430EADF56512%21109419&authkey=AJcMP-7Yp86PWoE"
    download_path = f"{kaist_path}/../{filename}"

    # make sure that kaist path exists
    Path(kaist_path).mkdir(parents=True, exist_ok=True)

    log(f"[UpdateDataset::getKaistData] Getting Kaist dataset from source. Downloading it to {download_path}. (Note that it can take quite some time).")
    r = requests.get(url, stream=True)
    with open(download_path, 'wb') as f:
        total_length = int(r.headers.get('content-length'))
        for chunk in progress.bar(r.iter_content(chunk_size=1024), expected_size=(total_length/1024) + 1): 
            if chunk:
                f.write(chunk)
                f.flush()


    log(f"[UpdateDataset::getKaistData] Extracting data from {download_path}. (Note that it can take up to 10-20 minutes).")
    # with tarfile.open(download_path, 'r') as archive:
    #     archive.extractall()

    with tarfile.open(download_path, 'r') as tar:
        # Go over each member
        for member in tqdm(iterable=tar.getmembers(), total=len(tar.getmembers())):
            # Extract member
            tar.extract(member=member)

"""
    Returns true if generated dataset does not match the expected options
"""
# EEHA (2026-10-18): equalization is applied twice at base generation (LLVIP base stored as PNG); bases
# generated before this change lack this key and are regenerated instead of reused.
EQUALIZATION_PASSES = 2
# EEHA (2026-10-23): fused inputs restored to the old visible YCrCb round trip (rgb_thermal_mix.process_image).
# Bases generated before lack this key and are regenerated, so no fused image of the unfixed code is reused.
FUSION_INPUT_REVISION = '2026-10-23'

def resetDatset(options, dataset_format, rgb_eq, thermal_eq, distortion_correct = True, relabeling = True, record_path = None):
    # EEHA (audit 2026-10-13): the record lives inside the dataset's own YOLO folder, so it always
    # describes that folder (it used to be a single file shared by KAIST and LLVIP).
    if record_path is not None and os.path.exists(record_path):
        data = parseYaml(record_path)
        log(f"Previous dataset generated as: format {data['dataset_format']}; rgb_eq: {data['rgb_eq']}; thermal_eq: {data['thermal_eq']}; distortion_correct: {data['distortion_correct']}; relabeling: {data['relabeling']}.")
        log(f"Current  dataset requested as: format {dataset_format}; rgb_eq: {rgb_eq}; thermal_eq: {thermal_eq}; distortion_correct: {distortion_correct}; relabeling: {relabeling}.")
            
        # Dataset format does not affect -> all formats are generated
        #if 'dataset_format'in data and data['dataset_format'] == dataset_format and \
        if  'rgb_eq' in data and data['rgb_eq'] == rgb_eq and \
            'thermal_eq' in data and data['thermal_eq'] == thermal_eq and \
            'distortion_correct' in data and data['distortion_correct'] == distortion_correct and\
            'relabeling' in data and data['relabeling'] == relabeling and \
            data.get('equalization_passes') == EQUALIZATION_PASSES and \
            data.get('fusion_input_revision') == FUSION_INPUT_REVISION:
            log(f"No dataset reset is needed.")
            return False
        # Just for logging
        # elif 'dataset_format' in data and 'rgb_eq' in data and 'thermal_eq' in data:
        #     log(f"Previous dataset generated as: format {data['dataset_format']}; rgb_eq: {data['rgb_eq']}; thermal_eq: {data['thermal_eq']}; distortion_correct: {data['distortion_correct']}; relabeling: {data['relabeling']}")
        #     log(f"Current  dataset requested as: format {dataset_format}; rgb_eq: {rgb_eq}; thermal_eq: {thermal_eq}; distortion_correct: {distortion_correct}; relabeling: {relabeling}.")

    return True
    
def dumpCacheFile(option, dataset_format, rgb_eq, thermal_eq, distortion_correct = True, relabeling = True, record_path = None):
    if os.path.exists(record_path):
        data = parseYaml(record_path)
    else:
        data = {'options': [], 'dataset_format': '-', 'rgb_eq': '-', 'thermal_eq': '-'}

    data['options'].append(option)
    data['dataset_format'] = dataset_format
    data['rgb_eq'] = rgb_eq
    data['thermal_eq'] = thermal_eq
    data['last_update'] = getTimetagNow()
    data['distortion_correct'] = distortion_correct
    data['relabeling'] = relabeling
    data['equalization_passes'] = EQUALIZATION_PASSES
    data['fusion_input_revision'] = FUSION_INPUT_REVISION
    data['options'] = list(set(data['options']))
    
    dumpYaml(record_path, data, mode = "w+")


def _option_materialized(dataset_yolo_path, option, only_test, condition_list=None):
    """True if <option>/images is COMPLETE (count == base lwir/images) in every required split
    (test-* if only_test, else all; restricted to condition_list when given).
    Complete (not just non-empty): a partial/interrupted generation is NOT considered
    materialized, so it gets completed (make_dataset's skip-if-exists fills the missing part)."""
    splits = [f for f in os.scandir(dataset_yolo_path)
              if f.is_dir() and (not only_test or f.name.startswith('test'))
              and set_matches_conditions(f.name, condition_list)]
    if not splits:
        return False
    for s in splits:
        imgs = os.path.join(s.path, option, images_folder_name)
        base = os.path.join(s.path, lwir_folder_name, images_folder_name)
        if not os.path.isdir(imgs):
            return False
        try:
            base_n = sum(1 for _ in os.scandir(base)) if os.path.isdir(base) else 0
            opt_n = sum(1 for _ in os.scandir(imgs))
        except OSError:
            return False
        # Vacío o parcial (menos imágenes que la base) -> NO materializado -> se completa.
        if opt_n == 0 or opt_n < base_n:
            return False
    return True


def checkDataset(options = [], dataset_format = 'kaist_coco', rgb_eq = 'none', thermal_eq = 'none',
                      distortion_correct = True, relabeling = True, only_test = False, condition_list = None):

    if options is None:
        log(f"[UpdateDataset::checkDataset] No options provided, no checking Kaist dataset", bcolors.WARNING)
        return

    if 'kaist' in dataset_format:
        lock_path = os.path.join(kaist_yolo_dataset_path, '../.dataset_generation.lock')
        dataset_path = kaist_path
        dataset_yolo_path = kaist_yolo_dataset_path
    elif 'llvip' in dataset_format:
        lock_path = os.path.join(llvip_yolo_dataset_path, '../.dataset_generation.lock')
        dataset_path = llvip_path
        dataset_yolo_path = llvip_yolo_dataset_path
    elif 'coco' in dataset_format:
        log(f"[UpdateDataset::checkDataset] Original COCO dataset does not need generation.", bcolors.WARNING)
        return
    else:
        log(f"[ERROR] [UpdateDataset::checkDataset] No conversion known for dataset format provided.", bcolors.ERROR)
        exit()
    # Locks to avoid re-generation of dataset while other scheduler is generating it
    
    log(f'[UpdateDataset::checkDataset] Try to acquire lock in {lock_path}.')
    with FileLock(lock_path) as lock:
        log(f'[UpdateDataset::checkDataset] Lock acquired in {lock_path}.')
        # Ensure input is a list
        if type(options) is not type(list()):
            options = [options]

        # Expand meta-options (e.g. 'split_late_4ch') that declare their atomic fusions via
        # 'expands_to'. Each atomic option then generates normally (own folder/fingerprint/cache).
        # No-op for ordinary options; keeps the split's data definition in one place (constants.py).
        expanded = []
        for o in options:
            sub = dataset_options.get(o, {}).get('expands_to')
            if sub:
                for s in sub:
                    if s not in expanded:
                        expanded.append(s)
            elif o not in expanded:
                expanded.append(o)
        if expanded != options:
            log(f"[UpdateDataset::checkDataset] Expanding meta-options {options} -> {expanded}.")
        options = expanded

        # Check if kaist dataset is already in the system
        if 'kaist' in dataset_format:
            if not os.path.exists(f"{dataset_path}/images"):
                log(f"[UpdateDataset::checkDataset] Kaist dataset could not be found in {dataset_path}. Downloading it from scratch.")
                getKaistData()
            else:
                log(f"[UpdateDataset::checkDataset] Kaist dataset found in {dataset_path}, no need to re-download.")
        
        # make sure that kaist-yolo path exists

        record_path = os.path.join(dataset_yolo_path, '.dataset_generation_options.cache')
        if os.path.exists(dataset_yolo_path) and resetDatset(options=options, dataset_format=dataset_format, rgb_eq=rgb_eq, thermal_eq=thermal_eq, distortion_correct=distortion_correct, relabeling=relabeling, record_path=record_path):
            log(f'[UpdateDataset::checkDataset] Deleting previous dataset generated as options does not match current request.', bcolors.WARNING)
            shutil.rmtree(dataset_yolo_path)

        Path(dataset_yolo_path).mkdir(parents=True, exist_ok=True)

        # Check that YOLO version exists or create it
        setfolders = [ f.path for f in os.scandir(dataset_yolo_path) if f.is_dir() ]
        options_found = [ f.name for f in os.scandir(setfolders[0]) if f.is_dir() ] if setfolders else []
        
        # log(f"{dataset_yolo_path = }")
        # log(f"[UpdateDataset::checkDataset] {setfolders = };\n{options_found =}\n")

        # ¿Está la base (lwir/visible) para la CONDICIÓN pedida? No basta con "algún set":
        # si se generó day y ahora se pide night, la carpeta night no existe y HAY que crearla.
        _cond_splits = [f for f in os.scandir(dataset_yolo_path)
                        if f.is_dir() and set_matches_conditions(f.name, condition_list)]
        _cond_base_ok = bool(_cond_splits) and all(
            os.path.isdir(os.path.join(f.path, lwir_folder_name)) for f in _cond_splits)
        if not _cond_base_ok:
            log(f"[UpdateDataset::checkDataset] Base labeling for condition {condition_list} missing in {dataset_yolo_path}. Generating lwir/visible sets for that condition.")

            if 'kaist' in dataset_format:
                kaistToYolo(dataset_format=dataset_format, rgb_eq=rgb_eq, thermal_eq=thermal_eq, distortion_correct=distortion_correct, relabeling=relabeling, condition_list=condition_list)
            elif 'llvip' in dataset_format:
                llvipToYolo(dataset_format=dataset_format, rgb_eq=rgb_eq, thermal_eq=thermal_eq, distortion_correct=distortion_correct, relabeling=relabeling)
            # Update with new options
            dumpCacheFile('lwir', dataset_format, rgb_eq, thermal_eq, distortion_correct, relabeling, record_path=record_path)
            dumpCacheFile('visible', dataset_format, rgb_eq, thermal_eq, distortion_correct, relabeling, record_path=record_path)
            setfolders = [ f.path for f in os.scandir(dataset_yolo_path) if f.is_dir() ]
            options_found = [ f.name for f in os.scandir(setfolders[0]) if f.is_dir() ] if setfolders else []
        else:
            log(f"[UpdateDataset::checkDataset] Base labeling for condition {condition_list} found in {dataset_yolo_path}, no re-label needed.")
        
        # log(f"{dataset_yolo_path = }")
        # log(f"[UpdateDataset::checkDataset] {setfolders = };\n{options_found =}\n")


        # Check that needed versions exist or create them (scope = only_test ? test splits : all)
        for option in options:
            # Already materialized for the requested scope -> nothing to do
            if _option_materialized(dataset_yolo_path, option, only_test, condition_list):
                log(f"[UpdateDataset::checkDataset] Option {option} already materialized for the requested scope. Skipping.")
                continue

            # An equivalent option (same fusion fingerprint) already materialized -> symlink it (same data).
            # early/middle/late_4ch all use combine_4ch; they differ only in the model, so the data is shared.
            equiv = next((o for o in dataset_options
                          if o != option
                          and dataset_options[o].get('version') == dataset_options[option].get('version')
                          and dataset_options[o].get('extension') == dataset_options[option].get('extension')
                          and _option_materialized(dataset_yolo_path, o, only_test, condition_list)), None)
            if equiv is not None:
                log(f"[UpdateDataset::checkDataset] Option {option} is identical to '{equiv}' (same fusion fingerprint). Symlinking for the requested scope instead of regenerating.")
                for split in os.scandir(dataset_yolo_path):
                    if not split.is_dir() or (only_test and not split.name.startswith('test')) or not set_matches_conditions(split.name, condition_list):
                        continue
                    equiv_path = os.path.join(split.path, equiv)
                    if os.path.exists(equiv_path):
                        updateSymlink(equiv_path, os.path.join(split.path, option))
                dumpCacheFile(option, dataset_format, rgb_eq, thermal_eq, distortion_correct, relabeling, record_path=record_path)
                continue

            # Otherwise (re)generate the missing part (only_test filters splits; make_dataset skips existing)
            log(f"[UpdateDataset::checkDataset] Generating option {option} (only_test={only_test}).")
            if "preprocess" in dataset_options[option]:
                dataset_options[option]["preprocess"](dataset_format)
            make_dataset(option=option, dataset_format=dataset_format, rgb_eq=rgb_eq, thermal_eq=thermal_eq, yolo_version_dataset_path=dataset_yolo_path, only_test=only_test, condition_list=condition_list)
            dumpCacheFile(option, dataset_format, rgb_eq, thermal_eq, distortion_correct, relabeling, record_path=record_path)

if __name__ == '__main__':
    parser = ArgumentParser(description="Checks if dataset exists in expected location and generates it if not (download, extract, reformat or regenerate).")
    parser.add_argument('-o', '--option', action='store', dest='olist',
                        type=str, nargs='*', default=dataset_options_keys,
                        help=f"Extra options of the datasets to be included (apart from downloaded lwir and visible). Available options are {dataset_options_keys}. Usage: -c item1 item2, -c item3")
    parser.add_argument('-df', '--dataset-format', dest='dformat', type=str, default=dataset_keys[1],
                        help=f"Format of the dataset to be generated. One of the following: {dataset_keys}")
    
    opts = parser.parse_args()

    option_list_default = list(opts.olist)
    dataset_format = opts.dformat
    
    if dataset_format not in dataset_keys:
        raise KeyError(f"Dataset format provided ({dataset_format}) is not part of the ones avalable: {dataset_keys}.")

    log(f"Update datasets with options: {opts}")
    answer = ""
    while answer not in ["y", "n"]:
        answer = input("Do you want to continue [Y/N]? ").lower()
    
    if answer == "y":
        checkDataset(option_list_default, dataset_format) # 'rgbt', 'hsvt' ... see rgb_thermal_mix.py for more info


