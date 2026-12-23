# yolo_test_utils

Tools to train, validate and compare YOLOv8 detectors on pairs of visible and thermal images. The repository covers the
whole path of an experiment:

- **Datasets:** converts [KAIST](https://soonminhwang.github.io/rgbt-ped-detection/) and
  [LLVIP](https://github.com/bupt-ai-cz/LLVIP) to the YOLO format and generates the fused images that each test needs.
- **Fusion methods:** channel combinations, PCA and factor analysis, wavelets and curvelets, and local filters as early
  fusion, plus models that fuse both images inside the network.
- **Test queue:** runs long batches of trainings and validations, with repetitions, and resumes them after an
  interruption.
- **Results analyzer:** a GUI to compare trainings, their variance and their precision-recall curves, and to export
  figures and tables.

It runs on a [modified version of YOLOv8](https://github.com/enheragu/ultralytics_yolov8), included as a submodule,
that accepts images with a different number of channels.

## 📄 Publications

Articles whose experiments were run with this repository. Articles 02, 03, 04 and 10 point to the tag
[`v2.1.0-icinco`](https://github.com/enheragu/yolo_test_utils/tree/v2.1.0-icinco).

- Heredia-Aguado, E., Valiente, D., Gil, A., Máximo, M., & Payá, L. (2024). Fusión estática de imágenes del espectro
  visible y térmico para una mejor detección de personas mediante Redes Neuronales Convolucionales: un análisis del
  rendimiento. In *Actas del Simposio de Robótica, Bioingeniería y Visión por Computador* (pp. 263-268), Badajoz.
  [hdl.handle.net/11000/32893](https://hdl.handle.net/11000/32893)
- Heredia-Aguado, E., Cabrera, J. J., Jiménez, L. M., Valiente, D., & Gil, A. (2025). Static Early Fusion Techniques
  for Visible and Thermal Images to Enhance Convolutional Neural Network Detection: A Performance Analysis. *Remote
  Sensing*, 17(6), 1060. [doi.org/10.3390/rs17061060](https://doi.org/10.3390/rs17061060)
- Heredia-Aguado, E., Alfaro-Pérez, M., Flores, M., Payá, L., Valiente, D., & Gil, A. (2025). A Robust Comparative
  Study of Adaptative Reprojection Fusion Methods for Deep Learning Based Detection Tasks with RGB-Thermal Images. In
  *Proceedings of the 22nd International Conference on Informatics in Control, Automation and Robotics (ICINCO 2025)*
  (pp. 313-320). SciTePress. [doi.org/10.5220/0013761800003982](https://doi.org/10.5220/0013761800003982)
- Heredia-Aguado, E., Alfaro-Pérez, M., Flores, M., Payá, L., Valiente, D., & Gil, A. A Comparative Evaluation of
  Reprojection-Based Multispectral Fusion for Deep Learning Detection Under Daytime and Nighttime Conditions.
  Extended version of the ICINCO 2025 paper, accepted for publication.
- Heredia-Aguado, E., Flores, M., Ballesta, M., Valiente, D., Payá, L., Gil, A., & Cabrera, J. J. (2026). Fusión
  temprana de imágenes multiespectrales mediante técnicas de reproyección para tareas de detección mediante
  algoritmos profundos: Un estudio comparativo. *Simposios del Comité Español de Automática (CEA)*, 2(2).
  [doi.org/10.64117/simposioscea.v2i2.174](https://doi.org/10.64117/simposioscea.v2i2.174)
- Heredia-Aguado, E., Flores, M., Cabrera, J. J., Valiente, D., & Gil, A. How Much Does Misalignment Hurt? Injecting
  Measured Misalignment into Visible–Thermal Early Fusion to Quantify Its Effect on Detection. Accepted at VISAPP 2027.

## 🚀 Installation

The code expects the repository in `~/eeha/yolo_test_utils`, and the scripts activate a virtual environment placed next
to it, in `~/eeha/venv`:

```sh
mkdir -p ~/eeha && cd ~/eeha
git clone --recurse-submodules https://github.com/enheragu/yolo_test_utils.git
python3 -m venv venv
source venv/bin/activate

cd yolo_test_utils
pip install -r requirements
pip install -r ultralitics_yolov8/requirements.txt
pip install -r gui-requirements                       # Only for the GUI
```

The background sessions of the test queue use `tmux`. On Ubuntu, the GUI may also need a system library:

```sh
sudo apt install tmux libxcb-cursor0
```

To work in another location, change the paths in [`src/config/paths.py`](src/config/paths.py) and
[`src/Dataset/constants.py`](src/Dataset/constants.py).

## 🗂️ Datasets

The datasets are not included. Download them from their authors and place them as follows:

```text
~/eeha/
├── kaist-cvpr15/
│   ├── images/                 # set00/V000/{lwir,visible}/I00000.jpg ...
│   └── annotations-xml-new/    # set00/V000/I00000.xml ...
└── LLVIP/
    ├── Annotations/            # 190001.xml ...
    ├── lwir/                   # train/ and test/
    └── visible/                # train/ and test/
```

The refined KAIST annotations are in
[kaist-dataset-relabeling](https://github.com/enheragu/kaist-dataset-relabeling), in the folder `annotations-xml-new`.
The lists of images of each split are in [`ImageSets`](ImageSets).

The first test that needs a dataset converts it to the YOLO format, in `~/eeha/kaist-yolo-annotated/` or
`~/eeha/llvip-yolo-annotated/`, and generates the fused images it asks for. Later tests reuse them. That folder is
deleted and generated again when a test asks for a different equalization, distortion correction or relabeling, so keep
nothing else in it.

## ▶️ Usage

The shell functions in [`scripts/scheduler_options.sh`](scripts/scheduler_options.sh) activate the environment and call
the Python scripts. Load them first:

```sh
source ~/eeha/yolo_test_utils/scripts/scheduler_options.sh
```

To receive a notification in [ntfy.sh](https://ntfy.sh) when a test ends, write the name of your topic in a `.env`
file at the root of the repository. Git ignores this file, and without it no notification is sent. Anyone who knows the
name of a topic can read it, so choose one that is hard to guess:

```sh
echo 'NTFY_TOPIC=your_topic_name' >> ~/eeha/yolo_test_utils/.env
```

### Run tests

Add tests to the queue and start it. This example trains a three-channel YOLOv8m five times on the night images of
KAIST, fused with the `vt` method:

```sh
eeha_schedule_new_test -c night -o vt -m yoloCh3m.yaml -df kaist_80_20 --path-name my_first_test -it 5
eeha_run_scheduler
```

Several values in `-c`, `-o` or `-m` add one test per combination, and tests can be added while the queue is running.
`eeha_run_scheduler` also accepts these options, to run a test directly before the queue. The main ones are:

| Option | Meaning |
|---|---|
| `-c`, `--condition` | Lighting condition: `day`, `night`, `mixed` or `all` |
| `-o`, `--option` | Input: `visible`, `lwir` or a fusion method, such as `vt`, `hsvt`, `4ch`, `pca`, `wavelet` or `ssim` |
| `-m`, `--model` | Model configuration, such as `yoloCh3m.yaml`, or the path to trained weights (`.pt`) |
| `-df`, `--dataset-format` | Dataset and split, such as `kaist_80_20` or `llvip_80_20` |
| `-rm`, `--run-mode` | `train` (default) or `val` |
| `-it`, `--iterations` | Number of repetitions |
| `-b`, `--batch` | Batch size for training (16 by default) |
| `-te`, `-rgbe` | Equalization of the thermal and the visible image: `none` (default), `clahe` or `expand` |
| `-path`, `--path-name` | Name of the group of results |
| `-rt`, `--result-tag` | Tag of a re-validation, see [below](#trainings-and-tagged-re-validations) |

In queued tests, always write the value of each option, also for the true/false ones (`--deterministic true`). The full
list of options is in [`src/argument_parser.py`](src/argument_parser.py), and the fusion methods are registered in
[`src/Dataset/constants.py`](src/Dataset/constants.py).

The results of each run are stored in the folder `detect` of the `runs_dir` set in Ultralytics. The GUI reads
`~/eeha/yolo_test_utils/runs/detect` and `~/eeha/kaist-cvpr15/runs/detect`, so `runs_dir` has to point to the `runs`
folder of one of them.

### Manage the queue

| Function | What it does |
|---|---|
| `eeha_print_test_queue` | Prints the pending and the running tests |
| `eeha_check_process` | Follows the log of the running test |
| `eeha_stop_scheduler` | Asks the queue to stop in an orderly way |
| `eeha_device0_scheduler`, `eeha_device1_scheduler` | Run the queue on GPU 0 or 1, in a background `tmux` session |
| `eeha_stop_device0_scheduler`, `eeha_stop_device1_scheduler` | Ask the queue of that GPU to stop |

Two environment variables adapt the queue to each machine:

```sh
export EEHA_TRAIN_DEVICE_TAG="4090"              # Labels the results with the machine that ran them
export EEHA_ACTIVE_TEST_TIMETABLE='15:30-06:00'  # Tests only start in this time slot, but may end after it
```

## 📊 Results analyzer

```sh
eeha_run_gui
```

The GUI compares individual trainings and groups of repetitions, with curves, tables and percentiles. With
`--load_from_cache` it opens the stored data without looking for new results.

A selection can be saved as a preset and rendered later without opening the window. The presets in
[`gui_presets`](gui_presets) are examples:

```sh
cd ~/eeha/yolo_test_utils
python src/gui_render_preset.py --preset gui_presets/advanced_early_fusion/kaist_night_all_fusion_methods.yaml --output my_figures/
```

### Trainings and tagged re-validations

Every training run stores its own validation in `runs/detect/<eq>/<group>/<rep>/results.yaml`. A
validation launched later with `--result-tag <tag>` (cross-dataset, modality ablation, distorted
test set...) re-evaluates that same trained model and stores its results in
`runs/detect/<eq>/<group>/<rep>/<tag>/<run>/results.yaml`.

The analyzer discovers those runs structurally (a results file whose grandparent directory is a
training rep), so a new tag needs no code change, and lists each tag as a virtual model
`<group>@<tag>` holding the same reps as the training group it comes from. Therefore the N
re-validated reps behave as one more variance set (mean, percentiles, tables and plots included),
and never mix with the training group they come from.

Each entry merges the training metadata of its rep (train curves, args, best epoch, duration) with
the validation of the tagged run (metrics, test set, number of images). RAW files are never
modified: the merge only happens in memory and in the GUI cache.

The `Validation:` selector of each tab chooses what is listed: `training` (default, the same view
as before tagged runs existed), one tag, or `all` to compare a method with its re-validations side
by side. The `npzfix` tag is the exception: being a correction of the validation of the rep itself,
it replaces the metrics of its parent instead of being listed apart.

## 📁 Content

| Folder | Content |
|---|---|
| [`src/Dataset`](src/Dataset) | Conversion of KAIST and LLVIP to the YOLO format, and fusion methods (`fusion_methods`) |
| [`src/Dataset_review`](src/Dataset_review) | Analysis of the datasets: splits, histograms, image metrics and [contribution of each modality](src/Dataset_review/review_contribution/README.md) |
| [`src/YoloExecution`](src/YoloExecution) | Training and validation, on top of the YOLOv8 submodule |
| [`src/GUI`](src/GUI) | Results analyzer |
| [`src/utils`](src/utils), [`src/config`](src/config) | Shared utilities and paths |
| [`scripts`](scripts) | Shell functions and auxiliary scripts |
| [`yolo_config`](yolo_config) | Model configurations and dataset templates |
| [`ImageSets`](ImageSets) | Lists of images of each split |
| [`gui_presets`](gui_presets) | Presets of the GUI |
| `ultralitics_yolov8` | Submodule with the modified YOLOv8 |
| `deprecated`, `src/0_deprecated` | Old scripts, kept for reference |

Other scripts that run on their own:

- `src/Dataset/update_datset.py` prepares a dataset and its fused images without training.
- `src/coco_eval_validations.py` computes the standard COCO metrics of the stored validations.
- `src/export_runs_deposit.py` exports the results of a list of runs, without weights or images, for a data deposit.
- `src/gui_export_pr_curves.py` exports the precision-recall curves of a preset as JSON.

## 🤝 Acknowledgments

This repository has grown over several research projects, shown below in chronological order. It started within the
projects PROMETEO/2021/075, funded by Generalitat Valenciana, and TED2021-130901B-I00, funded by
MICIU/AEI/10.13039/501100011033 and by the European Union NextGenerationEU/PRTR. It continues within the project
PID2023-149575OB-I00, funded by MICIU/AEI/10.13039/501100011033 and by FEDER, UE, and the project CIPROM/2024/8, funded
by Generalitat Valenciana, Conselleria de Educación, Cultura, Universidades y Empleo (program PROMETEO 2025). It is
developed at the Automation, Robotics and Computer Vision research group (ARVC) of the Instituto de Investigación en
Ingeniería de Elche (I3E), Universidad Miguel Hernández.

<p align="center">
  <img src="media/funding.png"
       alt="Funding, in chronological order: project PROMETEO/2021/075 (Generalitat Valenciana, 2021-2024), project TED2021-130901B-I00 (MICIU/AEI and NextGenerationEU/PRTR, 2022-2025), project PID2023-149575OB-I00 (MICIU/AEI and FEDER, UE, 2024-2027) and project CIPROM/2024/8 (Generalitat Valenciana, PROMETEO 2025, 2025-2029). Developed at the ARVC group of the I3E, Universidad Miguel Hernández."
       width="100%" />
</p>

## ⚖️ License

Copyright (C) 2023-2026 Enrique Heredia-Aguado.

This repository is distributed under the [GNU Affero General Public License v3.0](LICENSE) (AGPL-3.0). Its training
and validation code runs on a [modified version](https://github.com/enheragu/ultralytics_yolov8) of
[Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics), which uses the same license. The code taken from
other projects, with its source and license, is listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

The KAIST and LLVIP datasets are not part of this repository and keep the terms of their authors.

## 🐛 Bug reports & Contact

If you find a bug or have a question, please [open an issue](https://github.com/enheragu/yolo_test_utils/issues) or
contact the maintainer by [email](mailto:e.heredia@umh.es).
