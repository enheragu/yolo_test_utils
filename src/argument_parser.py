#!/usr/bin/env python3
# encoding: utf-8

'''
    File with variables configuring path an setup info and utils
'''

import os
import sys

from pathlib import Path
from argparse import ArgumentParser, ArgumentTypeError


from utils import log, bcolors
from Dataset import dataset_tags_default, option_list_default, model_list_default, condition_list_default

# Import paths from centralized config (single source of truth)
from config import yolo_output_path, yolo_output_path_2, yolo_output_log_path, repo_path, home


###################################
#     Argument input handling     #
###################################

def iterations_arg(value):
    """--iterations accepts an int, or the literal 'all' for run-time auto-discovery:
    when 'all', -m is treated as a group dir and every eligible trained model found under it
    AT RUN TIME is validated (so models trained by earlier queue entries get picked up)."""
    if str(value).strip().lower() == 'all':
        return 'all'
    return int(value)


def configArgParser():
    parser = ArgumentParser(description="Handle operations with YOLOv8, both Validation and Training. Tests will be executed iteratively from all combinations of the configurations provided (condition, option and model).")
    parser.add_argument('-c', '--condition', action='store', dest='clist', metavar='CONDITION',
                        type=str, nargs='*', default=None, choices=condition_list_default,
                        help=f"Condition from which datasets to use while training. Available options are {condition_list_default}. Usage: -c item1 item2, -c item3")
    parser.add_argument('-o', '--option', action='store', dest='olist', metavar='OPTION',
                        type=str, nargs='*', default=None, choices=option_list_default,
                        help=f"Option of the dataset to be used. Available options are {option_list_default}. Usage: -c item1 item2, -c item3")
    parser.add_argument('-m', '--model', action='store', dest='mlist', metavar='MODEL',
                        type=str, nargs='*', default=model_list_default,
                        help=f"Model(s): a config name {model_list_default}, or a path to trained weights (.pt) "
                             f"for re-validation/cross-eval. Usage: -m item1 item2")  ## EEHA: choices dropped so trained .pt paths are accepted (the model loader validates downstream)
    # Commented for now as it is called using env var. Is set in handleArguments to None by default
    #  parser.add_argument('-d', '--device', dest='device',
                        # default=None, choices=['cpu', '0', '1', 'None'],
                        # help="Device to run on, i.e. cuda --device '0' or --device '0,1,2,3' or --device 'cpu'.")
    # parser.add_argument('-ca', '--cache', dest='cache',
    #                     type=str, default="ram", choices=['ram','disk'], # Disk needed to load npy images
    #                     help="True/ram, disk or False. Use cache for data loading. To load '.npy' or '.npz' files disk option is needed.")
    parser.add_argument('-p', '--pretrained', dest='pretrained',
                        type=bool, default=False, 
                        help="Whether to use a pretrained model.")
    parser.add_argument('-rm','--run-mode', action='store', dest='run_mode', metavar='MODE',
                        type=str, nargs='*', default=['train'], choices=['val', 'train'],
                        help="Run as validation or test mode. Available options are ['val', 'train']. Usage: -c item1 item2, -c item3")
    parser.add_argument('-path','--path-name', default=None, type=str, 
                        help="Path in which the results will be stored. If set to None a default path will be generated.")
    parser.add_argument('-test','--test-name', default=None, type=str,
                        help="Test name. Implies changes in the path in which it will be stored. Left to 'None' for a default test name.")
    parser.add_argument('-rt','--result-tag', dest='result_tag', default=None, type=str,
                        help="Optional tag for re-validation / cross-eval outputs (e.g. 'npzfix', 'cross_llvip'). Labels ntfy logs and the output subfolder; leave None for a normal run.")
    parser.add_argument('-vp', '--val-protocol', dest='val_protocol', default='default', type=str,
                        choices=['default', 'train'],
                        help="Val-only. 'default': standalone validation settings (DEFAULT_CFG: NMS IoU 0.7, square "
                             "batches, FP32), the behaviour so far. 'train': the trainer's own validation, i.e. how "
                             "validation_0 of a training run is produced (the run's args.yaml + batch x2, rectangular "
                             "batches, FP16). Use 'train' to re-evaluate a trained run under its training protocol "
                             "(EEHA 2026-10-23). In queue entries always give the value explicitly.")
    parser.add_argument('--ablate', dest='ablate', default=None, type=str,
                        choices=['thermal', 'visible'],
                        help="Val-only: ablate one input modality at validation time by replacing "
                             "the channel(s) with their per-image mean before the model (4-channel "
                             "models: thermal = ch 3, visible = ch 0-2). Used to measure modality "
                             "reliance of trained models (early/middle/late/split fusion). Combine "
                             "with -rm val and --result-tag ablate_th / ablate_vis.")
    parser.add_argument('-df', '--dataset-format', dest='dformat', type=str, default=dataset_tags_default[1], choices=dataset_tags_default,
                        help=f"Format of the dataset to be generated. One of the following: {dataset_tags_default}")
    parser.add_argument('-d', '--dataset', dest='dataset', type=str, default=None,
                        help=f"YAML file with dataset configuration")
    parser.add_argument('-it', '--iterations', dest='iterations', type=iterations_arg, default=1, help="Repetitions to run sequentially, or 'all' to auto-discover & validate every trained model found under -m (a group dir) at run time.")
    parser.add_argument('-b', '--batch', dest='batch', type=int, default=16, help='Batch size when training.')
    parser.add_argument('-te', '--th_equalization', dest='thermal_eq',
                        type=str, default="none", choices=['none','clahe','expand'], # Equalization to thermal image: clahe, linear, no equalization..
                        help="What type of equalization is applied to the thermal channel.")
    parser.add_argument('-rgbe', '--rgb_equalization', dest='rgb_eq',
                        type=str, default="none", choices=['none','clahe','expand'], # Equalization to rgb image: clahe, linear, no equalization..
                        help="What type of equalization is applied to the rgb image.")
    
    def str2bool(v):
        # Método para interpretar cadenas como booleanas
        if isinstance(v, bool):
            return v
        if v.lower() in ('yes', 'true', 't', 'y', '1'):
            return True
        elif v.lower() in ('no', 'false', 'f', 'n', '0'):
            return False
        else:
            raise ArgumentTypeError('Boolean value expected.')
    
    parser.add_argument('-det', '--deterministic', dest='deterministic', type=str2bool,
                    nargs='?', const=True, default=True,
                    help='Whether training process makes use of deterministic algorithms or not.')

    def distortion_arg(v):
        # bool (crop KAIST de siempre) O tag de nivel de inyección registrado en
        # Dataset/LLVIP/llvip_distortion.LEVELS (p.ej. 'dist75' -> warp del térmico LLVIP).
        # Conjunto CERRADO: un typo ('dist57') debe fallar aquí, nunca regenerar en
        # silencio sin distorsionar (ver scripts/HANDOFF_llvip_distortion_campaign.md).
        if isinstance(v, bool):
            return v
        s = str(v).lower()
        if s in ('yes', 'true', 't', 'y', '1'):
            return True
        if s in ('no', 'false', 'f', 'n', '0'):
            return False
        from Dataset.LLVIP.llvip_distortion import LEVELS
        if v in LEVELS:
            return str(v)
        raise ArgumentTypeError(f"Valor no reconocido: {v!r}. Usa true/false o un nivel de distorsión: {sorted(LEVELS)}")

    parser.add_argument('--distortion_correct', '--distortion', dest='distortion_correct', type=distortion_arg,
                    nargs='?', const=True, default=True,
                    help='true/false: corrección clásica en la generación (KAIST). O un tag de nivel '
                         '(p.ej. dist75) para INYECTAR desalineamiento en LLVIP (solo -df llvip_*).')
    parser.add_argument('--relabeling', dest='relabeling', type=str2bool,
                    nargs='?', const=True, default=True,
                    help='Whether the training will take into account the relabeling performed to the original dataset, or just the original labels.')
    # Forma corta ('-poa') OBLIGATORIA: getArgParseOptions (tabla de cola / GUI) solo registra
    # opciones con par corta+larga; sin ella el flag se pega como contenido a la columna
    # anterior en eeha_print_test_queue. Y en las entradas SIEMPRE con valor explícito
    # ('--purge-option-after true'): add_new_test hace product(*values) y un flag sin valor
    # (lista vacía) aniquila la entrada entera en el re-encolado por STOP_REQUESTED.
    parser.add_argument('-poa', '--purge-option-after', dest='purge_option_after', type=str2bool,
                    nargs='?', const=True, default=False,
                    help='Tras terminar la entrada COMPLETA con éxito, borrar del dataset generado las '
                         'carpetas de la(s) opción(es) fusionadas de esta entrada para liberar disco '
                         '(campañas por tandas, p.ej. distorsión LLVIP). lwir/visible (la base con las '
                         'labels) NUNCA se purgan. Si la entrada falla no se purga nada (el resume '
                         'necesita el dataset intacto).')
    return parser

def handleArguments(argument_list = sys.argv[1:]):
    arg_dict = {}
    
    parser = configArgParser()
    opts = parser.parse_args(argument_list)

    condition_list = None if opts.clist is None else list(opts.clist)
    option_list = None if opts.olist is None else list(opts.olist)
    model_list = None if opts.mlist is None else list(opts.mlist)
    run_modes = None if opts.run_mode is None else list(opts.run_mode)

    if not opts.dataset:
        if opts.dformat not in dataset_tags_default:
            raise KeyError(f"Dataset format provided ({opts.dformat}) is not part of the ones avalable: {dataset_tags_default}.")

    # La inyección de desalineamiento (tag en --distortion_correct) solo está implementada
    # para LLVIP. Con KAIST sería un no-op silencioso (su rama usa el bool) -> error claro.
    if isinstance(opts.distortion_correct, str) and 'llvip' not in opts.dformat:
        raise KeyError(f"Distortion level '{opts.distortion_correct}' solo es válido con formatos llvip_* (recibido -df {opts.dformat}).")

    opts.device = None
    if "EEHA_TRAIN_DEVICE" in os.environ:
        device_value = os.getenv("EEHA_TRAIN_DEVICE")
        if device_value.isdigit():
            device_number = int(device_value)
            log(f"Device has been configured through ENV(EEHA_TRAIN_DEVICE) to {device_number}. Argparse had previously set it to {opts.device}.")
            opts.device = device_number
        else:
            raise TypeError(f"Invalid device set thorugh ENV(EEHA_TRAIN_DEVICE). Is not a number: {device_number}")

    if "EEHA_ACTIVE_TEST_TIMETABLE" in os.environ:
        timetable = str(os.getenv("EEHA_TRAIN_DEVICE"))
        log(f"Timetable configured, tests will only be executed between {timetable} hours")

    log(f"Options parsed:\n\t· condition_list: {condition_list}\n\t· option_list: {option_list}\n\t· model_list: {model_list};\n\t· run mode: {run_modes}")
    log(f"Extra options are: {opts}")
    return condition_list, option_list, model_list, opts
