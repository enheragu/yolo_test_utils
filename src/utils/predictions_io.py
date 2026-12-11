"""The one way to find, read and compress the predictions.json a YOLO validation saves.

A validation folder keeps its detections either as predictions.json (as the validator writes it) or as
predictions.json.gz (the same bytes, gzip-compressed to save disk). Every reader goes through this module, so it
works with both, and every md5 of the predictions is taken over the JSON bytes: a compressed file gives the same
md5 as the original, and the provenance already stored (coco_eval.json, bridge runs, analysis tables) still matches.

Standalone on purpose (standard library only): scripts outside yolo_test_utils import it with
    sys.path.append('<yolo_test_utils>/src/utils'); import predictions_io
"""
import gzip
import hashlib
import json
import os

PRED_JSON = 'predictions.json'
PRED_GZ = 'predictions.json.gz'


def _folder(path):
    """A validation folder, given the folder itself or the path of its predictions file."""
    path = os.fspath(path)
    return os.path.dirname(path) if os.path.basename(path) in (PRED_JSON, PRED_GZ) else path


def predictions_path(path):
    """Path of the predictions file of a folder: predictions.json if present, else predictions.json.gz, else None."""
    folder = _folder(path)
    for name in (PRED_JSON, PRED_GZ):
        candidate = os.path.join(folder, name)
        if os.path.isfile(candidate):
            return candidate
    return None


def has_predictions(path):
    return predictions_path(path) is not None


def read_predictions_bytes(path):
    """The JSON bytes exactly as the validator wrote them (decompressed if needed), or None if there is no file."""
    pred = predictions_path(path)
    if pred is None:
        return None
    if pred.endswith('.gz'):
        with gzip.open(pred, 'rb') as f:
            return f.read()
    with open(pred, 'rb') as f:
        return f.read()


def load_predictions(path):
    """The list of COCO detections of a folder, or None if it has no predictions file."""
    raw = read_predictions_bytes(path)
    return None if raw is None else json.loads(raw)


def predictions_md5(path):
    """md5 of the JSON bytes (the same for predictions.json and its .gz), or None if there is no file."""
    raw = read_predictions_bytes(path)
    return None if raw is None else hashlib.md5(raw).hexdigest()


def compress_predictions(path, level=6, expected_md5=None):
    """Replace predictions.json by predictions.json.gz, deleting the .json only once the .gz is verified.

    Steps: write the .gz to a temporary file in the same folder, flush it to disk, read it back and compare the md5
    of its content with the md5 of the .json, move it into place, copy the .json's times onto it and only then
    delete the .json. Any failed check leaves the .json untouched. Returns (status, md5):
      'compressed'  done; 'no_json' nothing to do; 'not_regular' the .json is a symlink or not a file (untouched);
      'verify_failed' the written .gz did not match (removed, .json kept);
      'gz_conflict' a .gz already exists with different content (both kept, needs a look);
      'md5_mismatch' expected_md5 was given (e.g. the md5 of the backup copy) and the .json differs (untouched).
    """
    folder = _folder(path)
    src = os.path.join(folder, PRED_JSON)
    dst = os.path.join(folder, PRED_GZ)
    if not os.path.lexists(src):
        return 'no_json', None
    if os.path.islink(src) or not os.path.isfile(src):
        return 'not_regular', None

    with open(src, 'rb') as f:
        raw = f.read()
    md5 = hashlib.md5(raw).hexdigest()
    if expected_md5 is not None and md5 != expected_md5:
        return 'md5_mismatch', md5
    st = os.stat(src)

    if os.path.exists(dst):
        # A previous run was interrupted between moving the .gz into place and deleting the .json.
        with gzip.open(dst, 'rb') as f:
            if hashlib.md5(f.read()).hexdigest() != md5:
                return 'gz_conflict', md5
    else:
        tmp = os.path.join(folder, f'.{PRED_GZ}.tmp-{os.getpid()}')
        try:
            with open(tmp, 'wb') as fobj:
                with gzip.GzipFile(filename=PRED_JSON, mode='wb', compresslevel=level, fileobj=fobj,
                                   mtime=int(st.st_mtime)) as gz:
                    gz.write(raw)
                fobj.flush()
                os.fsync(fobj.fileno())
            with gzip.open(tmp, 'rb') as f:
                if hashlib.md5(f.read()).hexdigest() != md5:
                    os.remove(tmp)
                    return 'verify_failed', md5
            os.replace(tmp, dst)
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)
        os.utime(dst, ns=(st.st_atime_ns, st.st_mtime_ns))

    os.remove(src)
    return 'compressed', md5
