#!/bin/bash
# ============================================================================
# torch 2.11 migration patches for the vendored ultralytics fork.
# LOCAL to the 5080 machines (A/B) only -- the 4090 (here) keeps the fork as-is.
# Behavior-preserving (API renames only). Idempotent. This script IS the doc of
# what differs on the Blackwell machines, for the paper.
# ============================================================================
set -e
F="$HOME/eeha/yolo_test_utils/ultralitics_yolov8/ultralytics"

# [1] torch.load default flipped to weights_only=True in torch>=2.6.
#     The fork loads full checkpoints (not just tensors) -> needs weights_only=False.
sed -i "s/torch\.load(file, map_location='cpu')/torch.load(file, map_location='cpu', weights_only=False)/g" "$F/nn/tasks.py"
sed -i "s/torch\.load(f, map_location=torch\.device('cpu'))/torch.load(f, map_location=torch.device('cpu'), weights_only=False)/g" "$F/yolo/utils/torch_utils.py"

echo "[patch] torch.load weights_only=False applied:"
grep -rn "weights_only=False" "$F/nn/tasks.py" "$F/utils/torch_utils.py" | sed 's#.*/ultralytics/#  ultralytics/#'

# [2] numpy>=2.0 REMOVED np.trapz (renamed to np.trapezoid). The fork uses np.trapz in
#     metrics.py compute_ap (AP/mAP during VALIDATION) -> AttributeError on the 5080s
#     (numpy 2.4.6) at every validation. Conditional fallback = UNIVERSAL (numpy<2 keeps
#     np.trapz; numpy>=2 uses np.trapezoid; identical trapezoidal integration -> same metric).
#     Applied on ALL 3 machines (harmless on the 4090's numpy 1.26). Idempotent (no re-match once patched).
sed -i "s/ap = np.trapz(np.interp(x, mrec, mpre), x)  # integrate/ap = (np.trapz if hasattr(np, 'trapz') else np.trapezoid)(np.interp(x, mrec, mpre), x)  # integrate (np.trapz->trapezoid numpy>=2)/" "$F/yolo/utils/metrics.py"

echo "[patch] np.trapz->trapezoid fallback applied:"
grep -n "np.trapezoid" "$F/yolo/utils/metrics.py" | sed 's#^#  metrics.py:#'

# [3] Lecturas npz TRANSITORIAS malas (Bad CRC-32 / zipfile.BadZipFile en np.load) bajo carga alta de
#     I/O en las 5080 -> tumbaban el training del item (el fichero esta OK; re-lectura funciona 10/10,
#     verificado). FIX: reintento (4x, sleep 0.3) en load_image de yolo/data/base.py (+ 'import time').
#     Marcador en el codigo: "reintento ante lecturas TRANSITORIAS". Behavior-preserving. Aplicado
#     2026-08-06 en el working-tree del fork y desplegado a A/B por rsync. Multi-linea -> NO se
#     re-aplica con sed; si el fork se resetea, re-aplicar el retry en load_image desde el working-tree.
echo "[patch] base.py retry-on-read (npz Bad CRC-32) check:"
grep -q "reintento ante lecturas TRANSITORIAS" "$F/yolo/data/base.py" && echo "  presente OK" || echo "  AUSENTE -> re-aplicar retry en load_image (base.py)"
