# Third-party notices

`yolo_test_utils` is distributed under the AGPL-3.0 license (see `LICENSE`). It uses or includes the work below.

## Ultralytics YOLOv8

- Used in: the submodule `ultralitics_yolov8`, a modified version of YOLOv8, and the model and training configurations
  of `yolo_config`, which are based on those of Ultralytics. The submodule has its own third-party notices, with the
  CFT and ICAFusion blocks used by `yoloCh4_middle_cft_v1.yaml` and `yoloCh4_middle_icafusion_v1.yaml`.
- Source: https://github.com/ultralytics/ultralytics
- License: AGPL-3.0 (see `LICENSE`)

## brambox (EAVISE)

- Used in: the function `compute_lamr` of `src/GUI/compute_plot_data.py`, adapted from the function `lamr` of brambox 1.1.0.
- Source: https://gitlab.com/EAVISE/brambox
- License: MIT

```
Copyright 2017 EAVISE

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
documentation files (the "Software"), to deal in the Software without restriction, including without
limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the
Software, and to permit persons to whom the Software is furnished to do so, subject to the following
conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions
of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED
TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF
CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
DEALINGS IN THE SOFTWARE.
```
