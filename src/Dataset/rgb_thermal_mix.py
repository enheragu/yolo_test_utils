#!/usr/bin/env python3
# encoding: utf-8


import os, errno
from pathlib import Path
import shutil
import time

from statistics import mean, stdev

from p_tqdm import p_map
from multiprocessing.pool import Pool
from functools import partial

import numpy as np
import cv2 as cv

# Small hack so packages can be found
if __name__ == "__main__":
    import sys
    sys.path.append('./src')

from utils import log, bcolors, updateSymlink
# from .check_dataset import checkImageLabelPairs
from Dataset.constants import dataset_options, dataset_keys, kaist_yolo_dataset_path, images_folder_name, labels_folder_name ,lwir_folder_name, visible_folder_name, set_matches_conditions
from Dataset.th_equalization import th_equalization, rgb_equalization


test = None
test_plot = False

def process_image(yolo_dataset_path, folder, combine_method, option_path, dataset_format, rgb_eq, thermal_eq, extension, image):
    # log(f"Processing image {image} from {folder} dataset")

    thermal_image_path = os.path.join(yolo_dataset_path,folder,lwir_folder_name,images_folder_name,image)
    rgb_image_path = os.path.join(yolo_dataset_path,folder,visible_folder_name,images_folder_name,image)

    rgb_img = cv.imread(rgb_image_path)
    th_img = cv.imread(thermal_image_path, cv.IMREAD_GRAYSCALE) # It is enconded as BGR so still needs merging to Gray

    # cv.imread puede devolver None de forma TRANSITORIA (contencion de disco o carrera durante el
    # reset+regeneracion del dataset). Reintentar unas veces evita que un cvtColor sobre None tumbe
    # todo el item de golpe. Si tras los reintentos sigue vacia, error CLARO con la ruta concreta
    # (autodiagnosticable) en vez de un opaco '!_src.empty()' de OpenCV.
    _retries = 0
    while (rgb_img is None or th_img is None) and _retries < 5:
        time.sleep(0.5)
        if rgb_img is None:
            rgb_img = cv.imread(rgb_image_path)
        if th_img is None:
            th_img = cv.imread(thermal_image_path, cv.IMREAD_GRAYSCALE)
        _retries += 1
    if rgb_img is None:
        raise RuntimeError(f"[process_image] cv.imread devolvio None (imagen ausente/ilegible) tras {_retries} reintentos: {rgb_image_path}")
    if th_img is None:
        raise RuntimeError(f"[process_image] cv.imread devolvio None (imagen ausente/ilegible) tras {_retries} reintentos: {thermal_image_path}")

    start_time = time.perf_counter()
    
    # EEHA (2026-10-18): no equalization here any more; both passes are applied when the base images are
    # generated (kaistToYolo / llvipToYolo), so fused inputs keep the two passes they always had.
    # EEHA (2026-10-23): ...except the visible round trip. The old code called rgb_equalization(rgb_img, rgb_eq)
    # here unconditionally; with 'none' that is a lossy BGR->YCrCb->BGR round trip that every model trained
    # with a non-equalized visible channel received. Keep it so regenerated inputs match the trained ones.
    if str(rgb_eq).lower() == 'none':
        rgb_img = rgb_equalization(rgb_img, 'none')

    base, _ = os.path.splitext(f"{option_path}/{image}")
    new_img_path = base + extension
    image_combined = combine_method(rgb_img, th_img, path = new_img_path)

    end_time = time.perf_counter()
    total_time = end_time - start_time
    return image_combined, total_time

def make_dataset(option, dataset_format = 'kaist_coco', rgb_eq = 'none', thermal_eq = 'none', yolo_version_dataset_path = kaist_yolo_dataset_path, only_test = False, condition_list = None):
    if option not in dataset_options:
        log(f"[RGBThermalMix::make_dataset] Option {option} not found in dataset generation options. Not generating.", bcolors.WARNING)
        return
    if 'merge' not in dataset_options[option]:
        # Meta-options (e.g. 'split_late_4ch' with 'expands_to') have no merge fn of their own;
        # they are expanded into atomic options upstream in checkDataset. Never generate them directly.
        log(f"[RGBThermalMix::make_dataset] Option {option} has no 'merge' fn (meta/expands_to option). Skipping direct generation.", bcolors.WARNING)
        return
    
    symlink_created = 0
    processed_images = {}
    dataset_processed = 0
    execution_time_all = []
    # Iterate each of the datasets
    log(f"[RGBThermalMix::make_dataset] Process {option} option dataset (ext {dataset_options[option]['extension']}):")
    for folder in os.listdir(yolo_version_dataset_path):
        if not os.path.isdir(os.path.join(yolo_version_dataset_path,folder)):
             continue
        if only_test and not folder.startswith('test'):
            continue  # only_test: fuse only the test split(s), skip train-*
        if not set_matches_conditions(folder, condition_list):
            continue  # condition-scoped: skip splits of other conditions (day/mixed cuando se pide night, etc.)

        # Images as new dataset option to new path with its labels
        option_path = os.path.join(yolo_version_dataset_path,folder,option,images_folder_name)
        Path(option_path).mkdir(parents=True, exist_ok=True)
        # Symlink to labels instead of deepcopy to save memory
        updateSymlink(os.path.join(yolo_version_dataset_path,folder,lwir_folder_name,labels_folder_name), 
                        os.path.join(yolo_version_dataset_path,folder,option,labels_folder_name))
        # shutil.copytree(os.path.join(yolo_version_dataset_path,folder,lwir_folder_name,labels_folder_name), 
        #                 os.path.join(yolo_version_dataset_path,folder,option,labels_folder_name), 
        #                 dirs_exist_ok=True)

        images_list = os.listdir(os.path.join(yolo_version_dataset_path,folder,lwir_folder_name,images_folder_name))
        ext = dataset_options[option]['extension']
        # Incremental: skip images whose fused output already exists (fills only the missing part)
        images_list_create = [image for image in images_list
                              if image not in processed_images
                              and not os.path.exists(os.path.join(option_path, os.path.splitext(image)[0] + ext))]
        images_list_symlink = [image for image in images_list if image in processed_images]
        
        # Only N images to be faster during testing. They are displayed and computed one by one
        if test:
            images_list_create = images_list_create[:test]
            for image in images_list_create[:test]:
                # Creating visualization windows
                process_image(yolo_version_dataset_path, folder, dataset_options[option]['merge'], option_path, dataset_format, rgb_eq, thermal_eq, dataset_options[option]['extension'], image)
                if test_plot:
                    fused_image = cv.imread(option_path + image)
                    cv.namedWindow("Image fussion", cv.WINDOW_AUTOSIZE)
                    cv.imshow("Image fussion", fused_image)     # Display the resulting frame

                    # check keystroke to exit (image window must be on focus)
                    key = cv.pollKey()
                    # key = cv.waitKey()
                    if key == ord('q') or key == ord('Q') or key == 27:
                        break
        else:
            # Iterate images multiprocessing.
            # EEHA (generation RAM): the previous `with Pool()` created an EXTRA unused pool (its
            # pool.map was commented out) -> cpu_count idle processes holding RAM; removed. p_map
            # already creates its own pool. Bound it to EEHA_GEN_WORKERS (default min(cpu_count,12)) so
            # generation (each worker loads RGB+thermal and computes the fusion) does not exhaust RAM
            # on the 5080s (31GB). Raise/lower via env EEHA_GEN_WORKERS for more speed or less RAM.
            _gen_workers = int(os.environ.get('EEHA_GEN_WORKERS', 0)) or min(os.cpu_count() or 8, 12)
            func = partial(process_image, yolo_version_dataset_path, folder, dataset_options[option]['merge'], option_path, dataset_format, rgb_eq, thermal_eq, dataset_options[option]['extension'])
            results = p_map(func, images_list_create, num_cpus=_gen_workers, ncols=170, desc=f"                          {option.title()} fusion: ")

            execution_times = [result[1] for result in results]
            execution_time_all.extend(execution_times)
        
        # Symlink
        for image in images_list_symlink:
            symlink_created +=1
            current_image = processed_images[image]
            img_path = os.path.join(option_path,image)
            for replace_ext in ['.png', '.jpg']:
                current_image = current_image.replace(replace_ext, dataset_options[option]['extension'])
                img_path = img_path.replace(replace_ext, dataset_options[option]['extension'])
            # log(f"\t · Creating symlink for {image} from {current_image} to {img_path}")
            updateSymlink(current_image, img_path)
        log(f"\t· [{dataset_processed}] Processed {folder} dataset ({len(images_list_create)} images; {len(images_list_symlink)} symlink), output images were stored in {option_path}")

        dataset_processed += 1
        processed_images = {**processed_images, **{image: os.path.join(option_path,image) for image in images_list_create}}
        # log(f"Not creating images as they already exist, creating symlink to previous generated image: {images_list_symlink}")
        
        if test:
            log(f"Test mode enabled for {test} images. Finished processing {folder}.")
            break

        # checkImageLabelPairs(os.path.join(yolo_version_dataset_path,folder,option))
    log(f"[RGBThermalMix::make_dataset] Created {symlink_created} symlinks instead of repeating images.")
    if execution_time_all:
        std = stdev(execution_time_all) if len(execution_time_all) > 1 else 0.0
        log(f"[RGBThermalMix::make_dataset] Fussion method for option {option} took on average {mean(execution_time_all)}s (std: {std}) on each image (for {dataset_format}).")
    else:
        log(f"[RGBThermalMix::make_dataset] Option {option} already materialized for the requested scope; nothing re-fused (for {dataset_format}).")


if __name__ == '__main__':
    
    test = None
    test_plot = False

    from argparse import ArgumentParser

    option_list_default = dataset_options.keys()
    option_list_default = dataset_options.keys()
    arg_dict = {}
    parser = ArgumentParser(description="Dataset generation with fussed images between visual and thermal.")
    parser.add_argument('-o', '--option', action='store', dest='olist', metavar='OPTION',
                        type=str, nargs='*', default=option_list_default,
                        help=f"Option of the dataset to be used. Available options are {option_list_default}. Usage: -o item1 item2, -o item3")
    parser.add_argument('-f', '--dataset_format', action='store', dest='dataset_format', metavar='FORMAT',
                        type=str, default='kaist_coco',
                        help=f"Format of the dataset to be generated. Default is 'kaist_coco'. Available options are {dataset_keys}.")
    opts = parser.parse_args()

    dataset_generate = list(opts.olist)  # dataset_options.keys()
    log(f"Compute datasets for {dataset_generate} conditions.")
    
    if test:
        log(f"Only computes subtest of {test} images for each dataset as test mode is enabled.")
    
    for option in dataset_generate:
        make_dataset(option, 
                     dataset_format=opts.dataset_format, 
                     rgb_eq='none', 
                     thermal_eq='none', 
                     yolo_version_dataset_path=kaist_yolo_dataset_path)