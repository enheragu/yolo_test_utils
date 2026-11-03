#!/usr/bin/env python3
# encoding: utf-8

import os

# --- Cap BLAS/OMP threads per process (avoid nested oversubscription) ---
# The fusion runs Pool(cpu_count) worker processes. BLAS-heavy methods (e.g.
# fa: sklearn PCA/FactorAnalysis + np.linalg.eigh) would otherwise each spawn
# cpu_count BLAS threads -> cpu_count^2 threads (observed load ~131 on 16 HW
# threads = thrashing). One BLAS thread per worker keeps the process-level
# parallelism (Pool) without nested thread contention. Single-threaded methods
# (curvelet, channel ops) are unaffected. setdefault respects any user override.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
import sys
import glob
import shutil
import time
import traceback

from datetime import datetime

from Dataset.update_datset import checkDataset
from Dataset.constants import kaist_path
from test_scheduler import TestQueue, stop_env_var
from test_scheduler import isTimetableActive, sleep_until

from utils import Logger, log, log_ntfy, logCoolMessage, bcolors, getGPUTestID
from Dataset import generateCFGFiles, clearCFGFIles
from utils import getGPUTestIDTag
from argument_parser import handleArguments, yolo_output_log_path, yolo_output_path_2

sys.path.append('.')
import src # Imports __init__.py defined in paralel to this script

def discover_models(group, tag):
    """Auto-discovery for `--iterations all`. Glob `group` (relative to runs/detect, or absolute) for every
    eligible trained model NOT already re-validated for `tag`, and return an ordered dict
    {abs best.pt path: path_base '<group_rel>/<rep_name>/<tag>'}. Because this runs when the queue entry
    EXECUTES (not when it was enqueued), models trained by earlier queue entries are included.
    Eligible = weights/best.pt + (results.yaml|results_reconstructed.yaml) + no EEHA_GUI_IGNORE."""
    # Models save under ultralytics' SETTINGS['runs_dir'] (machine-specific: kaist-cvpr15/runs on the
    # 4090, yolo_test_utils/runs on the 5080s). Hardcoding kaist_path/runs looked in an EMPTY dir on
    # the 5080s -> discover found no models -> every `--iterations all` val (cross_llvip, mono) no-op'd
    # there (recorded finished_ok, produced 0 results). Same fix already applied to _count_completed_iterations.
    from ultralytics.yolo.utils import SETTINGS
    detect = os.path.join(SETTINGS['runs_dir'], 'detect')
    group = group.rstrip('/')
    gdir = group if os.path.isabs(group) else os.path.join(detect, group)
    group_rel = os.path.relpath(gdir, detect)
    out = {}
    for rep in sorted(glob.glob(gdir + '/*/')):
        if os.path.exists(os.path.join(rep, 'EEHA_GUI_IGNORE')):
            continue
        bp = os.path.join(rep, 'weights', 'best.pt')
        if not os.path.exists(bp):
            continue
        if not (os.path.exists(os.path.join(rep, 'results.yaml')) or
                os.path.exists(os.path.join(rep, 'results_reconstructed.yaml'))):
            continue
        if tag and glob.glob(os.path.join(rep, tag, '*', 'results.yaml')):
            continue  # already re-validated for this tag (idempotent on re-runs / resume)
        rep_name = os.path.basename(rep.rstrip('/'))
        out[bp] = f"{group_rel}/{rep_name}/{tag}" if tag else f"{group_rel}/{rep_name}"
    return out


def _count_completed_iterations(resume_rel_path):
    """Count fully-finished sibling iterations of a crashed run, so a power-cut resume does not
    re-run (or duplicate) iterations that already completed. A finished iteration's results.yaml
    carries the post-train metadata block (top-level 'fusion_metadata:') that TestTrainYolo writes
    only AFTER trainer.train() returns; the crashed run lacks it. resume_rel_path is the crashed run
    path relative to runs/detect. NOTE: counts every complete iteration under the same path_name base
    -- intended, since those are iterations you already have toward the requested total."""
    # Los reps los guarda ultralytics bajo SU propio SETTINGS['runs_dir']/detect (machine-specific:
    # kaist-cvpr15/runs en la 4090, yolo_test_utils/runs en las 5080), porque TestTrainYolo pone
    # args['name']=path_name y deja 'project' sin poner. Estaba hardcodeado a yolo_output_path_2, que
    # en las 5080 apunta a kaist-cvpr15/runs/detect (VACIO alli) -> contaba siempre 0 -> el resume por
    # corte re-lanzaba el total de iteraciones, DUPLICANDO. Derivar del runs_dir real vale para todas.
    from ultralytics.yolo.utils import SETTINGS
    real_detect_base = os.path.join(SETTINGS['runs_dir'], 'detect')
    parent = os.path.dirname(os.path.join(real_detect_base, resume_rel_path))
    count = 0
    for sub in glob.glob(os.path.join(parent, '*', '')):
        # A rep marked EEHA_GUI_IGNORE is an erroneous run (e.g. 2N cache-npy duplication) that is being
        # re-trained: it must not count toward the requested total, or a resumed re-train runs too few iterations.
        if os.path.exists(os.path.join(sub, 'EEHA_GUI_IGNORE')):
            continue
        results_yaml = os.path.join(sub, 'results.yaml')
        if not os.path.exists(results_yaml):
            continue
        try:
            with open(results_yaml) as fh:
                if any(line.startswith('fusion_metadata:') for line in fh):
                    count += 1
        except OSError:
            continue
    return count


def _checkpoint_finished(last_pt):
    """True if last_pt is an ALREADY-FINISHED ultralytics training (checkpoint epoch == -1), i.e.
    resuming it would raise "training is finished, nothing to resume". Lets the resume path skip a
    dead-end in-place resume (which was failing the whole item and abandoning its remaining reps)
    and run the remaining reps fresh instead. Missing/unreadable checkpoint -> treated as not finished."""
    try:
        import torch
        return torch.load(last_pt, map_location='cpu').get('epoch', 0) == -1
    except Exception:
        return False


def purge_options_after_success(opts, option_list):
    """--purge-option-after: libera disco borrando las carpetas de opción fusionadas de la
    entrada que ACABA DE TERMINAR BIEN (campañas por tandas; regenerar es determinista).
    Reglas: lwir/visible jamás (base + labels de todo lo demás); meta-opciones se expanden
    (split_late_4ch -> 4ch,4ch_visible,4ch_lwir); un dir de opción que sea symlink
    (equivalencia por fingerprint) se des-linka, nunca rmtree a través de él; al final se
    limpian symlinks hermanos que hayan quedado colgando."""
    from Dataset.constants import (kaist_yolo_dataset_path, llvip_yolo_dataset_path,
                                   dataset_options, lwir_folder_name, visible_folder_name)
    root = kaist_yolo_dataset_path if 'kaist' in opts.dformat else llvip_yolo_dataset_path
    protected = {lwir_folder_name, visible_folder_name}

    targets = []
    for o in (option_list or []):
        sub = dataset_options.get(o, {}).get('expands_to')
        targets.extend(sub if sub else [o])
    targets = [t for t in dict.fromkeys(targets) if t not in protected]
    if not targets:
        log("[purge] nada que purgar (solo opciones base/protegidas).")
        return

    removed = []
    for split in sorted(os.scandir(root), key=lambda d: d.name):
        if not split.is_dir():
            continue
        for t in targets:
            p = os.path.join(split.path, t)
            if os.path.islink(p):
                os.remove(p); removed.append(p + ' (symlink)')
            elif os.path.isdir(p):
                shutil.rmtree(p); removed.append(p)
        # symlinks de equivalencia que apuntaban a una opción recién purgada -> fuera
        # (os.path.exists sigue el enlace: False sobre un symlink == colgando)
        for d in os.scandir(split.path):
            if os.path.islink(d.path) and not os.path.exists(d.path):
                os.remove(d.path); removed.append(d.path + ' (symlink colgando)')
    log(f"[purge] {len(removed)} carpetas de opción purgadas en {root}: "
        + ", ".join(os.path.relpath(r, root) for r in removed[:12])
        + (" ..." if len(removed) > 12 else ""))


def wait_for_disk_space(path, poll_s=100):
    """Disk preflight before each iteration: block until at least EEHA_MIN_FREE_GB
    (default 10) is free on `path`'s filesystem, alerting via ntfy while paused."""
    min_free_gb = float(os.getenv('EEHA_MIN_FREE_GB', '10'))
    warned = False

    while True:
        try:
            free_gb = shutil.disk_usage(path).free / (1024 ** 3)
        except OSError:
            return

        if free_gb >= min_free_gb:
            if warned:
                log(f"[disk] {free_gb:.1f} GB free >= {min_free_gb} GB -> resuming.", bcolors.OKGREEN)
                log_ntfy(
                    title="Disk OK, resuming",
                    msg=f"{free_gb:.1f} GB free on {path}. Tests resume.",
                    tags="white_check_mark"
                )
            return free_gb

        if not warned:
            log_ntfy(
                title="Low disk - tests paused",
                msg=(
                    f"Only {free_gb:.1f} GB free on {path} (< {min_free_gb} GB). "
                    f"Tests PAUSED; free space to auto-resume."
                ),
                tags="warning"
            )
            warned = True

        log(f"[disk] {free_gb:.1f} GB free < {min_free_gb} GB threshold -- pausing {poll_s}s.", bcolors.ERROR)
        time.sleep(poll_s)


def ask_yes_no(question):
    while True:
        print(f"{question} (y/n): ")
        response = input().strip().lower()
        if response in ['y', 'yes']:
            return True
        elif response in ['n', 'no']:
            return False
        else:
            print("Answer with 'y' or 'n'.")



import threading
import psutil
import faulthandler
"""
    Review unfinished threads and processes status launched from this script.

    terminate_process (bool): If true forces termination of all child processes found
"""
def monitor_threads_and_processes(terminate_process=False):
    parent = psutil.Process()
    try:
        children = parent.children(recursive=True)
    except psutil.Error:
        children = []

    log(f"Total child processes: {len(children)}", bcolors.WARNING)
    # Zombie/already-dead children raise psutil.ZombieProcess / NoSuchProcess on name()/cmdline()/etc.
    # The validations already finished and wrote results before this cleanup runs, so a dead child here
    # must NEVER turn a successful run into a "FAILED TEST EXECUTION". Guard every psutil call.
    for child in children:
        try:
            log(f"PID: {child.pid}, Name: {child.name()}, Status: {child.status()}", bcolors.WARNING)
            log(f"\t· Cmdline: {child.cmdline()}", bcolors.WARNING)
            log(f"\t· CPU Time: {child.cpu_times()}", bcolors.WARNING)
            log(f"\t· Memory Info: {child.memory_info()}", bcolors.WARNING)
        except (psutil.NoSuchProcess, psutil.ZombieProcess, psutil.AccessDenied) as e:
            log(f"\t· (skip child {getattr(child, 'pid', '?')}: {e})", bcolors.WARNING)

        if terminate_process:
            try:
                log(f"\t· Terminating process {child.pid}...", bcolors.WARNING)
                child.terminate()
                child.wait(timeout=10)
                log(f"\t· Process {child.pid} terminated.\n", bcolors.WARNING)
            except (psutil.NoSuchProcess, psutil.ZombieProcess, psutil.AccessDenied, psutil.TimeoutExpired) as e:
                log(f"\t· (could not terminate {getattr(child, 'pid', '?')}: {e})", bcolors.WARNING)

    active_threads = threading.enumerate()
    log(f"Total active threads: {len(active_threads)}", bcolors.WARNING)
    for thread in active_threads:
        log(f"\t· Thread Name: {thread.name}, Thread ID: {thread.ident}, Is daemon: {thread.daemon}", bcolors.WARNING)
    
    # log("Thread Tracebacks:", bcolors.WARNING)
    # faulthandler.dump_traceback()

if __name__ == '__main__':
    logger = Logger(yolo_output_log_path)
    test_queue = TestQueue()

    if len(sys.argv) > 1:
        log(f"Add new test to queue: {sys.argv[1:]}")
        next_test = sys.argv[1:]
        resume_path = None
    else:
        next_test, resume_path = test_queue.check_resume_test()
        if next_test and not ask_yes_no('Do you want te resume test (y) or cancel and get next pending test (n)?'):
            next_test = None
            resume_path = None
        if next_test is None:
            next_test = test_queue.get_next_test()
        else:
            # check_resume_test() (unlike get_next_test) does NOT set executing_test -> a resumed
            # item that fails/finishes would be skipped by finished_test(), leaving NO finished_failed
            # (nor finished_ok) record even though its ntfy already fired. Track it so resumed items
            # are recorded like any freshly-popped one.
            test_queue.executing_test = next_test
    while next_test:

        logCoolMessage(f"START TEST EXECUTION")
        index = 0
        discover_paths = None
        try:
            condition_list, option_list, model_list, opts = handleArguments(next_test)

            # --iterations all -> expand the group given in -m into the trained models present RIGHT NOW.
            if opts.iterations == 'all':
                discover_paths = discover_models(model_list[0], getattr(opts, 'result_tag', None))
                model_list = list(discover_paths.keys())
                opts.iterations = 1  # each discovered model is validated once
                log(f"[discover] {len(model_list)} eligible model(s) under '{next_test[next_test.index('-m') + 1]}' "
                    f"(tag={getattr(opts, 'result_tag', None)})")

            if discover_paths is not None and not model_list:
                # discover entry but the group is already fully re-validated -> no-op, skip dataset gen
                # (avoids regenerating test npz for nothing -- matters for slow fa/curvelet).
                log("[discover] no eligible models to validate right now; skipping dataset generation.")
                dataset_config_list = []
            elif not opts.dataset:
                checkDataset(options=option_list, dataset_format=opts.dformat,
                             rgb_eq=opts.rgb_eq, thermal_eq=opts.thermal_eq,
                             distortion_correct=opts.distortion_correct,
                             relabeling=opts.relabeling,
                             only_test=('val' in opts.run_mode and 'train' not in opts.run_mode),
                             condition_list=condition_list)

                dataset_config_list = generateCFGFiles(condition_list, option_list, dataset_tag = opts.dformat)
            else:
                fallback_option = option_list[0] if option_list else 'unknown_option'
                fallback_condition = condition_list[0] if condition_list else None
                dataset_config_list = [(opts.dataset, fallback_condition, fallback_option)]

        except Exception as e:
            log(f"Problem generating dataset or configuration files for {next_test}.", bcolors.ERROR)
            log(f"Catched exception: {e}", bcolors.ERROR)
            log(traceback.format_exc(), bcolors.ERROR)
            
            logCoolMessage(f"EXCEPTION. FAILED TEST EXECUTION", bcolors.ERROR)

            raw_msg = f"Problem generating dataset or configuration files for {next_test}\n"
            raw_msg += f"Catched exception: {e}"
            log_ntfy(raw_msg, success=False)
            test_queue.finished_test(False)

            ### ALREADY FINISHED EVERYTHING, MOVE LOG FILE WITH ERROR TAG
            #   NEEDS TO BE CLOSED BEFOREHAND
            sys.stdout.retagOutputFile("exception")
            dataset_config_list = [] # Set to empty to avoid loop

        try:
            # EEHA ntfy: for VAL-only items (val; --iterations all validates N models) do not notify per
            # model -> it saturates ntfy.sh's daily quota. Accumulate and send a SINGLE notification when
            # the item ends (N models in T). Training keeps the per-iteration notification (each rep is long).
            _is_val_only = ('val' in opts.run_mode and 'train' not in opts.run_mode)
            _item_start = datetime.now()
            _val_count = 0
            for dataset, condition, option in dataset_config_list:
                for _mi, yolo_model in enumerate(model_list):
                    base_yolo_model = yolo_model  # preserve original spec; the resume branch reassigns yolo_model to last.pt
                    # Power-cut resume: skip iterations that already finished so a crash mid-campaign
                    # neither re-runs nor duplicates completed runs. Only narrows on the resumed model
                    # (resume_path is consumed at index 0); fresh runs keep the full requested count.
                    if resume_path is not None:
                        completed = _count_completed_iterations(resume_path)
                        # If the checkpoint we were about to resume is itself an ALREADY-FINISHED
                        # training (crash after the rep reached its last epoch but before the scheduler
                        # advanced), ultralytics check_resume() raises "training is finished, nothing to
                        # resume" -> the whole item was failing and its remaining reps got abandoned.
                        # Detect it, count that rep as done, and run the remaining reps FRESH.
                        _resume_ckpt = f'{yolo_output_path_2}/{resume_path}/weights/last.pt'
                        if _checkpoint_finished(_resume_ckpt):
                            iterations_to_run = max(0, opts.iterations - completed)
                            log(f"[resume] {_resume_ckpt} is already a finished training; counting it "
                                f"as done and running the remaining {iterations_to_run} iteration(s) fresh.",
                                bcolors.WARNING)
                            resume_path = None
                        else:
                            iterations_to_run = max(1, opts.iterations - completed)
                            log(f"[resume] {completed} completed iteration(s) under "
                                f"{os.path.dirname(resume_path)}; running {iterations_to_run} more "
                                f"(1 resumed + {iterations_to_run - 1} new) to reach {opts.iterations}.",
                                bcolors.WARNING)
                    else:
                        iterations_to_run = opts.iterations
                    for index in range(iterations_to_run):
                        log("--------------------------------------------------------------------------")
                        log(f"Start iteration {index+1}/{iterations_to_run}")
                        iter_start = datetime.now()
                        ret, init_time = isTimetableActive()
                        if not ret:
                            log_ntfy(title="Pause tests", msg=f"Pause requested for tests.", tags = "")
                            sleep_until(init_time)
                            log_ntfy(title="Resume tests", msg=f"Pause finished for tests.", tags = "")

                        # Disk preflight: pause (never start a run that could fill the disk and crash
                        # mid-write, which corrupts the queue bookkeeping). Checks the checkpoint output FS.
                        wait_for_disk_space(yolo_output_path_2)

                        id = getGPUTestID()
                        
                        if resume_path is None:
                            yolo_model = base_yolo_model  # fresh iteration -> original model spec (a prior resume mutated yolo_model to last.pt)
                            opts.resume = False
                            if opts.test_name is None:
                                test_name = dataset.split("/")[-1].replace(".yaml","").replace("dataset_","") + id
                            else:
                                test_name = opts.test_name + id

                            pn_base = discover_paths.get(yolo_model) if discover_paths else opts.path_name
                            if pn_base is None:
                                if 'val' in opts.run_mode:
                                    path_name = "validate_" + yolo_model + "/" + test_name
                                elif 'train' in opts.run_mode:
                                    path_name = f'train_based_{yolo_model}/{test_name}'
                            else:
                                path_name = pn_base + "/" + test_name
                            path_name = path_name + "_" + datetime.now().strftime("%Y%m%d_%H%M%S")
                        else:
                            path_name = resume_path
                            resume_path = None # Reset :)
                            yolo_model = f'{yolo_output_path_2}/{path_name}/weights/last.pt'
                            # Explicit last.pt path (not True/False): ultralytics check_resume() then
                            # restores optimizer/EMA/LR schedule + start_epoch AND the original save_dir,
                            # so training continues IN-PLACE (same folder, no duplicate) from the saved
                            # epoch. resume=False restarts from epoch 0; resume=True would glob the
                            # globally-newest last.pt (wrong run if anything trained since the crash).
                            opts.resume = yolo_model
                            log(f"Resume in-place from checkpoint {yolo_model}")

                        test_queue.updateCurrentExecutingPath(path_name)
                        for mode in opts.run_mode:
                            # Both YoloExecution functions are added here so that variables
                            # that need to be ovewrytten take place before adding all that
                            # code
                            if mode == 'val':
                                from YoloExecution.validation_yolo import TestValidateYolo
                                TestValidateYolo(dataset, yolo_model, path_name, opts, logger.log_file_name, option)

                            elif mode == 'train':
                                from YoloExecution.train_yolo import TestTrainYolo
                                TestTrainYolo(dataset, yolo_model, path_name, opts, logger.log_file_name, option)
                        
                        # EEHA fix 2026-10-14. If stop is requested: re-queue exactly the iterations still
                        # missing for THIS item and park the whole pending queue in pending_stopped.yaml
                        # (remainder first). pending.yaml ends empty, so the keep-running loop ends and the
                        # watchdog does not relaunch (a new scheduler deletes STOP_REQUESTED at start, so the
                        # stop file alone could not stop the machine). Resume: TestQueue.unpark_pending().
                        # The previous code called next.next_test(...) -> AttributeError -> the item failed
                        # and its remaining iterations were lost.
                        if os.path.exists(stop_env_var):
                            remaining = iterations_to_run - (index + 1)
                            requeue = None
                            if remaining > 0:
                                requeue = [str(x) for x in next_test]
                                if '--iterations' in requeue and requeue.index('--iterations') < len(requeue) - 1:
                                    requeue[requeue.index('--iterations') + 1] = str(remaining)
                                else:
                                    requeue += ['--iterations', str(remaining)]
                            n_parked = test_queue.park_pending(first=requeue)
                            log(f"Stop requested ({stop_env_var}): {remaining} iteration(s) of this item re-queued; "
                                f"{n_parked} entry(ies) parked in {test_queue.pending_stopped_file}.", bcolors.WARNING)
                            log_ntfy(title="Stop requested",
                                     msg=f"Stop: {remaining} iteration(s) re-queued, {n_parked} entry(ies) parked.", tags = "")
                            break

                        iter_dur = str(datetime.now() - iter_start).split('.')[0]  # h:mm:ss (this single test)
                        # run type: train, or val tagged by --result-tag when present (e.g. npzfix / cross_llvip)
                        _tag = getattr(opts, 'result_tag', None)
                        run_type = 'train' if 'train' in opts.run_mode else (f'{_tag}-val' if _tag else 'val')
                        # In auto-discovery the discovered models are the units of work, so report "model i/N" and
                        # only the current model (its rep dir), not the whole list. iter_dur is this model's val time.
                        if discover_paths:
                            progress = f"model {_mi+1}/{len(model_list)}"
                            model_disp = os.path.basename(os.path.dirname(os.path.dirname(yolo_model)))  # <rep> dir
                        else:
                            progress = f"it {index+1}/{iterations_to_run}"
                            model_disp = str(model_list)
                        log(f"Options executed ({progress}) in {getGPUTestIDTag()} were:\n\t· {dataset = }\n\t· model: {model_disp};\n\t· run mode: {opts.run_mode} [{run_type}]; took {iter_dur}")
                        theq_msg = f"; with thermal_eq" if opts.thermal_eq != 'none' else ""
                        rgbeq_msg = f"; with rgb_eq" if opts.rgb_eq != 'none' else ""
                        # El timetag lo añade log_ntfy a TODAS las notificaciones (antes se ponía aquí
                        # a mano, lo que lo duplicaba tras centralizarlo). No lo repitas en el cuerpo.
                        raw_msg = (f"{run_type} ({progress}) took {iter_dur} "
                                   f"— {opts.dformat}; {os.path.basename(dataset)}; {model_disp}{theq_msg}{rgbeq_msg}.")
                        if _is_val_only:
                            _val_count += 1  # val: accumulate, single ntfy when the item ends (avoids saturating ntfy.sh)
                        else:
                            log_ntfy(raw_msg, success=True)  # train: per-iteration notification (each rep is long)
            monitor_threads_and_processes(terminate_process=True)
            logCoolMessage(f"CLEAN FINISH TEST EXECUTION")
            clearCFGFIles(dataset_config_list)
            test_queue.finished_test(True)
            # Purge DESPUÉS de contabilizar el éxito y en try propio: un fallo aquí no debe
            # convertir un run bueno en fallido (peor caso: no se libera el disco).
            if getattr(opts, 'purge_option_after', False):
                try:
                    purge_options_after_success(opts, option_list)
                except Exception as pe:
                    log(f"[purge] fallo NO fatal purgando opciones: {pe}", bcolors.ERROR)
            # EEHA ntfy: single aggregated notification per validation item (N models in T), instead of
            # N notifications (one per model) that saturated ntfy.sh's daily quota.
            if _is_val_only and _val_count > 0:
                _item_dur = str(datetime.now() - _item_start).split('.')[0]
                _tag = getattr(opts, 'result_tag', None)
                _rt = f"{_tag}-val" if _tag else 'val'
                _theq = "; with thermal_eq" if opts.thermal_eq != 'none' else ""
                _rgbeq = "; with rgb_eq" if opts.rgb_eq != 'none' else ""
                log_ntfy(f"{_rt}: {_val_count} model(s) validated in {_item_dur} "
                         f"— {option} {condition}; {opts.dformat}{_theq}{_rgbeq}.", success=True)

        except Exception as e:
            log(f"Options failed (at index {index}) were:\n\t· {dataset = }\n\t· {model_list = };\n\t· run mode: {opts.run_mode}", bcolors.ERROR)
            log(f"Catched exception: {e}", bcolors.ERROR)
            log(traceback.format_exc(), bcolors.ERROR)
            
            logCoolMessage(f"EXCEPTION. FAILED TEST EXECUTION", bcolors.ERROR)

            theq_msg = f"; with thermal_eq" if opts.thermal_eq != 'none' else ""
            rgbeq_msg = f"; with rgb_eq" if opts.rgb_eq != 'none' else ""
            raw_msg = f"Options failed (at index {index}/{opts.iterations}) were: dataset = {opts.dformat}; {os.path.basename(dataset)}; {model_list = }{theq_msg}{rgbeq_msg}."
            raw_msg += f"Catched exception: {e}"
            log_ntfy(raw_msg, success=False)
            test_queue.finished_test(False)

            ### ALREADY FINISHED EVERYTHING, MOVE LOG FILE WITH ERROR TAG
            #   NEEDS TO BE CLOSED BEFOREHAND
            sys.stdout.retagOutputFile("exception")
        
        # Gets next test for next iteration
        ## TBD check memory leak when continuous execution
        next_test = False #test_queue.get_next_test()
        if next_test:
            logger.renew()
    
    #log_ntfy(title="Finished all tests", msg=f"No more test to execute in queue in {getGPUTestIDTag()}. Process will be finished, add more test to be executed if you have any pending 😀", tags = "tada,woman_dancing")