
import sys

import torch

sys.path.append('.')
import src # Imports __init__.py defined in paralel to this script

path = '/home/arvc/eeha/yolo_test_utils/runs/detect/no_equalization_sameseed/day_vths_v2_4090/weights/last.pt'
model = torch.load(path) 

print(model)