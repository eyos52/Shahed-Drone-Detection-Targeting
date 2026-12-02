# Shahed-Drone-Detection-Targeting

Detection of Shahed-136 / Geran one-way attack drones, targeting deployment on
TI edge AI hardware (AM69A). SMU senior design, Fall 2026.

---

## Repository map

| path | what |
|---|---|
| `models/` | trained weights, training curves, confusion matrices. See **Models** below |
| `result_videos/` | annotated inference output on 13 clips, from the v7i model |
| `testing_methods/` | test-set collection pipeline, held-out evaluation, and results |
| `scripts/shahed_pipeline/` | dataset tooling — scoring, clustering, review sheets, selection |
| `ti_training/` | TIDL / YOLOv7-lite training path for the board |
| `dashboard/`, `server.py` | demo dashboard |
| `notebooks/` | Colab pipelines |
| `docs/` | design notes, scraping plan, test-set design |
| `compileOrt.py`, `compileOrt.sh` | ONNX compilation for the TI runtime |

Large media (full test-clip set, review candidates, training images, evidence
sheets) is in **Box**: `Senior Design TI Drone/` → `Training Set v1/` and
`Test Video Set/`.

## Models

| directory | arch | classes | note |
|---|---|---|---|
| `final_v7i_n_1280_e60/` | YOLOv8n | not, shahed | **current** — has `last.onnx` for the board |
| `final_v7i_1280_e60/` | YOLOv8s | not, shahed | superseded; the held-out evaluation measured this one |
| `final_v5i_1280_e40/` | YOLOv8s | bird, not, shahed | earlier, 3-class |
| `shahed_best.pt` | YOLOv8n | other, shahed | original Colab model |

All trained at 1280px on Roboflow exports of `e-yjnj4/shahed-y4fsd`.

## Evaluation status — read before quoting metrics

The metrics in `models/*/results.csv` and `per_class.csv` are **validation**
metrics. The directories named `test_best_1280/`, `test_last_1280/` and
`test_best_shahed_1280/` are not test results: all four committed confusion
matrices share identical ground truth (774 shahed, 1,175 not, 1,949 objects),
so they evaluated the validation split. The likely cause is a missing `test:`
key in the training `data.yaml` — Ultralytics' `split='test'` falls back to
`val` when it is absent.

Two further properties of the training data, both checkable from
`testing_methods/manifests/`:

- the shahed class is **99.2% synthetic renders** — 15 unique real source
  images in train (see `testing_methods/results/training_data_evidence/`)
- **41.6%** of validation and **44.7%** of test images share a source clip
  with train in the distractor classes

A held-out set of 12 newly collected, hand-annotated clips gives shahed mAP50
**0.091** (vs 0.845 reported), recall 0.235 at IoU 0.5 rising to 0.506 at IoU
0.1, and 604 false boxes on 1,647 frames annotated empty. Annotation quality
is uneven, so recall is a 0.09-0.5 range rather than a point estimate.

Full detail and the exhibits: [`testing_methods/results/`](testing_methods/results/).

## Dashboard

The `dashboard/` folder is the project dashboard. It opens a local video, runs the trained
YOLO model through a local Python backend, draws detection boxes, collects review notes, and
exports the review.

The dashboard intentionally starts empty. It does not show placeholder metrics or fake clips.
Values appear only after a real video is loaded or a real detections JSON is opened.

Run it locally:

```bash
source .venv/bin/activate
python server.py
```

Then open `http://127.0.0.1:5000/`.

In VS Code, open the project folder and use **Terminal > Run Task**:

- `Dashboard: serve locally` starts the dashboard at `http://127.0.0.1:5000/`.
- `Dashboard: run inference` can still run `models/shahed_best.pt` from the terminal and write JSON to
  `outputs/detections/`.
- `Dashboard: validate files` checks the dashboard JavaScript and inference script.

To run the trained YOLOv8 model and produce dashboard-ready JSON, see
`docs/DASHBOARD_DEPLOYMENT.md`.
