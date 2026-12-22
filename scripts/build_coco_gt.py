#!/usr/bin/env python3
# encoding: utf-8
"""
COCO ground-truth JSON of the three test sets of the series (KAIST day, KAIST night clean split, LLVIP), the files
that utils/coco_eval.py reads from COCO_GT_PATH.

Input: the YOLO test labels written by the dataset generation of this repository (KAIST with the refined
annotations of kaist-dataset-relabeling, LLVIP with its own), one folder per set with a <name>.txt per image and a
<set>.list with the image names: <labels>/day, <labels>/night, <labels>/llvip. Every image of a list is a
ground-truth image, with or without boxes. Image sizes are read from the LWIR images. Single class: 0 = person.
The numbers of images and boxes must equal those of the validations, or the script stops.

Usage (from the repository root):
    python scripts/build_coco_gt.py --labels <labels folder> <out_dir>
Writes <out_dir>/<set>.json and never overwrites.
"""
import os
import sys
import json
import argparse

from PIL import Image

home = os.path.expanduser('~')
ap = argparse.ArgumentParser(description='COCO ground truth of the test sets from the YOLO test labels.')
ap.add_argument('out_dir')
ap.add_argument('--labels', required=True, help='folder with day/, night/, llvip/ and their .list files')
ap.add_argument('--kaist_images', default=f'{home}/eeha/kaist-cvpr15/images', help='KAIST images root')
ap.add_argument('--llvip_images', default=f'{home}/eeha/LLVIP', help='LLVIP root')
a = ap.parse_args()

R = a.labels
KAIST_IMG = lambda n: os.path.join(a.kaist_images, '{}/{}/lwir/{}.jpg'.format(*n.split('_')))
SETS = {'kaist_day': ('day', KAIST_IMG, str, (12515, 11667)),
        'kaist_night': ('night', KAIST_IMG, str, (6549, 3792)),
        'llvip': ('llvip', lambda n: os.path.join(a.llvip_images, f'lwir/test/{n}.jpg'), int, (3463, 8302))}
out = a.out_dir
os.makedirs(out, exist_ok=True)
for key, (sub, img, id_type, (n_img, n_box)) in SETS.items():
    names = [l.strip() for l in open(f'{R}/{sub}.list') if l.strip()]
    W, H = Image.open(img(names[0])).size
    assert Image.open(img(names[-1])).size == (W, H)
    images, anns = [], []
    for n in names:
        images.append({'id': id_type(n), 'width': W, 'height': H, 'file_name': n})
        lab = f'{R}/{sub}/{n}.txt'
        if os.path.exists(lab):
            for line in open(lab):
                c, cx, cy, w, h = line.split()
                bw, bh = float(w) * W, float(h) * H
                anns.append({'id': len(anns) + 1, 'image_id': id_type(n), 'category_id': int(c),
                             'bbox': [float(cx) * W - bw / 2, float(cy) * H - bh / 2, bw, bh], 'area': bw * bh,
                             'iscrowd': 0})
    if (len(images), len(anns)) != (n_img, n_box):
        sys.exit(f'{key}: {len(images)} images and {len(anns)} boxes, expected {n_img} and {n_box}')
    with open(f'{out}/{key}.json', 'x') as f:
        json.dump({'images': images, 'annotations': anns, 'categories': [{'id': 0, 'name': 'person'}]}, f)
    print(key, W, H, len(images), 'images', len(anns), 'boxes')
