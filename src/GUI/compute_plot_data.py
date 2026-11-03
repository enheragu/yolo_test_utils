#!/usr/bin/env python3
# encoding: utf-8
"""
    Based on YAML data computes the plot information (interpolation of curves, compute metrics, etc)
"""


import math
import numpy as np
import inspect

from utils import log, bcolors
from GUI.gui_config import should_cache_data

# Extracted from https://github.com/Cartucho/mAP/blob/3605865a350859e60c7b711838d09c4e0012c774/main.py#L80
def log_average_miss_rate(mr, fppi):
    """
        log-average miss rate:
            Calculated by averaging miss rates at 9 evenly spaced FPPI points
            between 10e-2 and 10e0, in log-space.

        output:
                lamr | log-average miss rate

        references:
            [1] Dollar, Piotr, et al. "Pedestrian Detection: An Evaluation of the
            State of the Art." Pattern Analysis and Machine Intelligence, IEEE
            Transactions on 34.4 (2012): 743 - 761.
    """
    # if there were no detections of that class
    if mr.size == 0:
        return 0

    fppi_tmp = np.insert(fppi, 0, -1.0)
    mr_tmp = np.insert(mr, 0, 1.0)

    # Use 9 evenly spaced reference points in log-space
    ref = np.logspace(-2.0, 0.0, num = 9)
    result = np.zeros(ref.shape)
    for i, ref_i in enumerate(ref):
        # will always find at least 1 index, since min(ref) = 0.01 and min(fppi_tmp) = -1.0
        j = np.argwhere(fppi_tmp <= ref_i).flatten()
        if j.size:
            result[i] = mr_tmp[j[-1]]

    # log(0) is undefined, so we use the np.maximum(1e-10, ref)
    lamr = math.exp(np.mean(np.log(np.maximum(1e-10, ref))))

    return lamr


# Version from https://github.com/Tencent/ObjectDetection-OneStageDet/blob/master/brambox/boxes/statistics/mr_fppi.py
def compute_lamr(miss_rate, fppi, num_of_samples=9):
    import scipy.interpolate  
    """ Compute the log average miss-rate from a given MR-FPPI curve.
    The log average miss-rate is defined as the average of a number of evenly spaced log miss-rate samples
    on the :math:`{log}(FPPI)` axis within the range :math:`[10^{-2}, 10^{0}]`

    Args:
        miss_rate (list): miss-rate values
        fppi (list): FPPI values
        num_of_samples (int, optional): Number of samples to take from the curve to measure the average precision; Default **9**

    Returns:
        Number: log average miss-rate
    """
    samples = np.logspace(-2., 0., num_of_samples)
    interpolated = scipy.interpolate.interp1d(fppi, miss_rate, fill_value=(1., 0.), bounds_error=False)(samples)
    log_interpolated = np.log(np.maximum(1e-10, interpolated))
    lamr = np.exp(np.mean(log_interpolated))

    return lamr


def mr_fppi_from_store(store, max_f1_index=None, n_points=1000):
    """ MR-FPPI data rebuilt from the per-detection arrays stored in results.yaml ('data_store' of a class).

    The curves stored by the ultralytics fork (fppi_plot, mrfppi_plot, fppi, lamr) come from np.interp over
    confidences sorted in decreasing order, which np.interp does not support, so they are not usable (LAMR
    saturates at 1.0). Each results.yaml also keeps, per class, the confidence and IoU-0.5 TP flag of every
    prediction, the number of labels and the number of images, which is all the MR-FPPI curve needs.

    Returns, on the same grids as the fork (px = linspace(0, 1, n_points)):
        fppi_plot:   FPPI of the detections with confidence >= px
        mrfppi_plot: lowest MR reachable with FPPI <= px
        fppi:        FPPI at the max-F1 confidence (if max_f1_index is given)
        lamr:        log-average MR over nine FPPI references in [1e-2, 1e0] (Dollar et al., 2012), taking at
                     each reference the last point of the curve with FPPI <= reference (MR = 1 if none)
        r_check:     recall at the max-F1 confidence, to compare with the stored 'r'
    """
    conf = np.asarray(store['conf'], dtype=float)
    tp = np.asarray(store['tp'], dtype=float)
    px = np.linspace(0, 1, n_points)
    if conf.size == 0:                                   # no detections at all: MR = 1 everywhere
        out = {'fppi_plot': np.zeros(n_points), 'mrfppi_plot': np.ones(n_points), 'lamr': 1.0}
        if max_f1_index is not None:
            out.update({'fppi': 0.0, 'r_check': 0.0})
        return out
    order = np.argsort(-conf, kind='stable')
    conf, tp = conf[order], tp[order]
    n_labels, n_images = float(store['number_labels']), float(store['n_images'])
    tpc, fpc = np.cumsum(tp), np.cumsum(1.0 - tp)
    mr, fppi = 1.0 - tpc / n_labels, fpc / n_images

    def at_conf(curve, c, empty):
        k = np.searchsorted(-conf, -c, side='right')     # number of detections with confidence >= c
        return np.where(k > 0, curve[np.maximum(k - 1, 0)], empty)

    def mr_at_fppi(x):
        k = np.searchsorted(fppi, x, side='right')       # fppi is non-decreasing
        return np.where(k > 0, mr[np.maximum(k - 1, 0)], 1.0)

    refs = np.logspace(-2.0, 0.0, 9)
    out = {'fppi_plot': at_conf(fppi, px, 0.0),
           'mrfppi_plot': mr_at_fppi(px),
           'lamr': float(np.exp(np.mean(np.log(np.maximum(1e-10, mr_at_fppi(refs))))))}
    if max_f1_index is not None:
        c = px[int(max_f1_index)]
        out['fppi'] = float(at_conf(fppi, c, 0.0))
        out['r_check'] = float(at_conf(tpc / n_labels, c, 0.0))
    return out


def getBestTag(data):
    ## FILTER UNUSED DATA TO AVOID MEMORY CONSUMPTION
    last_fit_tag = 'pr_data_' + str(data['pr_epoch'] - 1)
    last_val_tag = 'validation_' + str(data['val_epoch'] - 1)

    if last_val_tag not in data or last_fit_tag not in data:
        last_fit_tag = 'pr_data_' + str(data['train_data']['epoch_best_fit_index'])
        last_val_tag = 'validation_' + str(data['train_data']['epoch_best_fit_index'])

    return last_fit_tag, last_val_tag


"""
    Old data format, is kept for retrocompatibility and will be called if no new data is found on
    YAML dict. Is to be deprecated but I want compatibility with previous test  executed.
"""
def compute_plot_data(data, dataset):
    data_filtered = {}
    # A tagged re-validation (cross_*, mono_*, dist*...) normally inherits the training metadata of
    # the rep it re-evaluates (see getResultsYamlData); it can only lack it when that rep has no
    # results file at all. For a plain training run a missing field means an INCOMPLETE/crashed run,
    # and the KeyError below must keep dropping it from the GUI (that is how such reps self-exclude).
    val_only = bool(dataset.get('val_tag'))
    try:
        last_fit_tag, last_val_tag = getBestTag(data)
        
        # MR, FPPI and LAMR: the fork stores them from np.interp over decreasing confidences, which is not usable.
        # When the data to rebuild them is in the file they are always replaced (no extra data is cached: these
        # fields are cached anyway); otherwise the previous behaviour applies, gated by the GUI configuration.
        node = data[last_fit_tag]
        store = node.get('data_store')
        if 'r_plot' in node and 'r' in node:
            node['mr_plot'] = [(1-np.array(r_plot)).tolist() for r_plot in node['r_plot']]
            node['mr'] = [(1-node['r'][0])]
        if store and 'max_f1_index' in node:
            max_f1_index = node['max_f1_index']
            per_class = [mr_fppi_from_store(s, max_f1_index) for s in store.values()]
            node['fppi_plot'] = [c['fppi_plot'].tolist() for c in per_class]
            node['mrfppi_plot'] = [c['mrfppi_plot'].tolist() for c in per_class]
            node['fppi'] = [per_class[0]['fppi']]
            node['lamr'] = [per_class[0]['lamr']]
            r_stored = float(np.ravel(node['r'])[0])
            if abs(per_class[0]['r_check'] - r_stored) > 0.01:
                log(f"[{inspect.currentframe().f_code.co_name}] data_store does not reproduce the stored recall "
                    f"({per_class[0]['r_check']:.4f} vs {r_stored:.4f}) in {dataset['key']}", bcolors.WARNING)
        elif 'fppi_plot' in node:
            if should_cache_data('fppi_plot') and 'fppi' not in node:
                node['fppi'] = [node['fppi_plot'][0][node['max_f1_index']]]
            if should_cache_data('lamr') and should_cache_data('mr_plot') and should_cache_data('fppi_plot'):
                node['lamr'] = [compute_lamr(np.array(node['mr_plot']).flatten(),
                                             np.array(node['fppi_plot']).flatten()).tolist()]

        # Filter data for caching
        exclude_from_validation = ['confusion_matrix'] if not should_cache_data('confusion_matrix') else []
        validation_data_filtered = {k: v for k, v in data[last_val_tag].items() if k not in exclude_from_validation}
        pr_data_filtered = {k: v for k, v in data[last_fit_tag].items() if k not in ['data_store']}
        data_filtered = {'validation_best': validation_data_filtered, 
                         'pr_data_best': pr_data_filtered,
                         'n_images': data['n_images'], 'dataset_tag': data['dataset_tag']
                        }
        if val_only:
            data_filtered['val_tag'] = dataset['val_tag']
        if not val_only or 'train_data' in data:
            data_filtered['train_data'] = data['train_data']
        if not val_only or 'pretrained' in data:
            data_filtered['pretrained'] = data['pretrained']
        if not val_only or 'dataset_info' in data:
            data_filtered['n_classes'] = data['dataset_info']['nc']
        if not val_only or 'system_data' in data:
            data_filtered['device_type'] = data['system_data']['device_type']
    except KeyError as e:
        log(f"[{inspect.currentframe().f_code.co_name}] Missing key in results data dict({dataset['key']}): {e}", bcolors.ERROR)
        return {}
    
    return data_filtered


PERCENTILE_MODES = ["best", "p50", "p75", "p90", "p95"]

