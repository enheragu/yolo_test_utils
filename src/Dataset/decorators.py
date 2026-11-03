
#!/usr/bin/env python3
# encoding: utf-8

from functools import wraps
import time
import os
import zipfile
import tempfile
from pathlib import Path

import numpy as np
import cv2 as cv


def _atomic_savez(target_npz, arr):
    """Atomic .npz save: write to a temp file in the SAME dir, flush+fsync, verify the
    CRC (testzip), and only then rename to the target (os.replace, atomic). If the
    process dies or the write is garbled mid-way, an orphan '.tmp_' is left and the
    TARGET is never a corrupt npz (it either stays absent -> skip-if-exists regenerates,
    or keeps the previous good one). Byte-content identical to np.savez_compressed, so
    test comparability is unaffected."""
    d = os.path.dirname(target_npz) or '.'
    Path(d).mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=d, prefix='.tmp_', suffix='.npz')
    try:
        with os.fdopen(fd, 'wb') as f:
            np.savez_compressed(f, image=arr)
            f.flush()
            os.fsync(f.fileno())
        with zipfile.ZipFile(tmp) as z:
            if z.testzip() is not None:
                raise IOError(f"[decorators] npz failed CRC check right after write: {target_npz}")
        os.replace(tmp, target_npz)
    except BaseException:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise


def save_image_if_path(func):
    @wraps(func)
    def wrapper(*args, path=None, **kwargs):
        result = func(*args, **kwargs)
        if path is not None and isinstance(result, np.ndarray):
            cv.imwrite(path, result)
            return None
        return result
    return wrapper

def save_npmat_if_path(func):
    @wraps(func)
    def wrapper(*args, path=None, **kwargs):
        result = func(*args, **kwargs)
        curvelet_max = None
        if isinstance(result, tuple):
            curvelet_max = result[1]
            name_search = result[2]
            name_replace = result[3]
            result = result[0]
        if path is not None:
            if isinstance(result, np.ndarray):
                # Atomic write (temp + CRC verify + rename): a killed/garbled generation
                # never leaves a corrupt .npz as the target. Content identical to a plain
                # np.savez_compressed -> tests stay comparable.
                base = path.replace('.png','').replace('.jpg','')
                _atomic_savez(base if base.endswith('.npz') else base + '.npz', result)
                if curvelet_max is not None:
                    cpath = base.replace(name_search, name_replace)
                    _atomic_savez(cpath if cpath.endswith('.npz') else cpath + '.npz', curvelet_max)
                return None
            else:
                raise ValueError("[Decorators] Result is not a numpy array, cannot save as npz.")
        return result
    return wrapper

# Decorator that measures time execution
def time_execution_measure(func):
    @wraps(func)
    def timeit_wrapper(*args, **kwargs):
        start_time = time.perf_counter()
        result = func(*args, **kwargs)
        end_time = time.perf_counter()
        total_time = end_time - start_time
        return result, total_time
    return timeit_wrapper