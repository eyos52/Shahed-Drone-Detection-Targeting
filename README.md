# Shahed-Drone-Detection-Targeting

Detection of Shahed-136 / Geran one-way attack drones in video, targeting deployment on TI edge AI
hardware (AM69A). SMU senior design, Fall 2026.

**Where things are**

| | |
|---|---|
| Code, model, notes | this repository |
| Training data (the `dataset_fall26` zip, about 700 MB) | Box: <https://smu.box.com/v/shahedDataset> |
| Test videos, review clips, evidence sheets | Box: `Senior Design TI Drone/Test Video Set/` |

Large media is not in git. The footage is third-party news and OSINT video, and this repository is
public.

---

## 1. The model

`models/shahed_n_fall26/` is the final model.

| | |
|---|---|
| Architecture | YOLOv8n (Ultralytics) |
| Classes | `0 not`, `1 shahed` |
| Input size | 1280 px (it was trained and should be run at 1280) |
| Training | 60 epochs on `final_fall26`, the last checkpoint is the one shipped |
| PyTorch weights | `models/shahed_n_fall26/weights/shahed_n_fall26.pt` |
| ONNX export | `models/shahed_n_fall26/weights/shahed_n_fall26.onnx` |

It was trained under the name `final_v7i_n_1280_e60` (the "v7i" iteration), so older logs and
`args.yaml` use that name. See `models/shahed_n_fall26/NOTE.md`.

The numbers in `results.csv`, `per_class.csv` and the `test_*` folders are **validation** scores on
frames the model trained on. They are not an estimate of performance on new footage. See
**Evaluation** below.

### Run it

```bash
pip install ultralytics
yolo predict model=models/shahed_n_fall26/weights/shahed_n_fall26.pt source=video.mp4 imgsz=1280 conf=0.25
```

### Retrain it

Download the dataset from Box, unzip it, then:

```bash
yolo detect train data=dataset_fall26/final_fall26/data.yaml model=yolov8n.pt \
  imgsz=1280 epochs=60 batch=16 scale=0.5 degrees=3 optimizer=SGD cos_lr=True seed=0
```

These are the settings recorded in `models/shahed_n_fall26/args.yaml`. Training from COCO-pretrained
`yolov8n.pt` is intentional. Do not fine-tune from older checkpoints (see the dataset notes).

---

## 2. The data

Everything is in the `dataset_fall26` zip on Box. Its contents:

| folder | what |
|---|---|
| `final_fall26/` | the training set (YOLO format, `data.yaml`, 4,996 train and 1,190 valid images) |
| `cv_folds_fall26/` + `make_cv_folds_fall26.py` | which video is in which cross-validation fold. The script rebuilds the 5 fold datasets from `final_fall26` |
| `closeup_test_fall26/` | 3 held-out close-up photos, never trained on |
| `real_images_fall26/` | 13 unseen videos for qualitative checks |
| `NAMING_fall26.md` | old-to-new name table (everything final is suffixed `_fall26`) |
| `data_classification_fall26.md` | **how the data was split and why. Read this first.** |

What the training set contains: about 600 real shahed frames (594 frames from 25 videos plus 8
close-up photos), each used three times with augmentation; 600 images where shahed cutouts are
pasted onto real backgrounds at various sizes; 150 synthetic renders; and about 2,400 negatives
(1,100 fighter jets, plus planes, birds and sky) labelled `not`.

Because the frames come from videos, **never split by frame**. Frames from one video are nearly
identical, so a random split leaks. Always split by video, as `cv_folds_fall26` does.

The source tweets and clips are listed in `data/x_video_urls.txt` and `data/x_audio_urls.txt`.
Posts get deleted over time, so the Box copies are the durable ones.

---

## 3. Evaluation

Three kinds of evidence, from weakest to strongest:

1. **Validation scores** in `models/*/results.csv`. These are inflated (see above). Do not quote them.
2. **5-fold cross-validation by video.** Each fold holds out whole videos the model never saw. This
   is the honest in-distribution estimate and is what the epoch count was chosen from. Folds are
   rebuilt with `make_cv_folds_fall26.py`.
3. **Held-out clips** (`testing_methods/`). 12 hand-annotated clips collected after training.
   Result for the shipped nano model: shahed mAP50 0.096, recall 0.215 at IoU 0.5 (0.51 at IoU 0.1), and 31% of
   empty frames get a false box. Results vary a lot by clip, and some labels are loose, so read
   `testing_methods/README.md` before quoting these. This is a much harder, more realistic test
   than the cross-validation.

### Known weaknesses (observed on earlier versions of this model)

- **False alarms on small dark objects.** Flapping birds, dust or debris, street lamps and faint
  smudges get called `shahed` in real video. The stock bird photos in the validation set hide this,
  so the validation false-alarm rate understates the real one.
- **Large close-ups** were often called `not` by the first versions. The pasted-cutout augmentation
  improved this but did not remove it.
- **Domain gaps.** Launch racks, FPV footage and thermal HUD video each appear in very few videos.
  New footage of those types is the most valuable next addition.

---

## 4. Repository map

| path | what |
|---|---|
| `models/` | trained weights, curves, confusion matrices |
| `testing_methods/` | find new footage (`discover/`), annotate it, score a model on it (`eval/`) |
| `data/shahed_pipeline/` | dataset tooling: scoring, clustering, review sheets, selection |
| `ti_training/` | TIDL YOLOv7-l-lite training path for the TI board (separate from the YOLOv8 model above) |
| `board/` | TI toolchain: compile the edge ONNX model for the AM69A runtime (see **TI board**) |
| `dashboard/` | review dashboard: front end, `server.py` backend, `run_inference.py` (video to detections JSON) |
| `data/` | source video URL lists (`x_shahed_urls_all.txt` is the full list) and the dataset tooling |

### TI board

Everything for the board is in `board/`. The board needs a **trimmed ONNX export** of the model, not
the plain `shahed_n_fall26.onnx`, and that trimmed model is the most important file in the project.
It lives at `board/models/shahed_edge_fall26.onnx`.

```bash
cd board
bash runme.sh                    # starts the SMU docker image, mounting this folder
# inside the container, from /home/root:
bash compileOrt.sh               # runs compileOrt.py, writes out/shahed_edge_fall26/artifacts
```

`compileOrt.py` also needs a folder of calibration images (`calibMix/`, not in this repository) and
TI's TIDL tools (`setup_env.sh`, `update_target.sh`). `ti_training/` is a separate YOLOv7-l-lite
path that TI's tools support natively.

### Dashboard

Run it from the repository root:

```bash
pip install -r dashboard/requirements.txt
USE_SLURM=0 python dashboard/server.py        # drop USE_SLURM=0 on the SMU cluster to run inference on a GPU node
```

Open <http://127.0.0.1:5000/>, load a video and click **Run model**. It uses the final model at
1280 px and draws the boxes. Its default confidence is 0.7. Lower it if detections look sparse. More in `dashboard/README.md`.

---

## 5. Future work

- **Sound detection.** Shaheds have a distinctive engine sound. Audio could detect one before it is
  visible, and it does not depend on lighting, which matters because night and thermal footage is
  the primary operational case. It would also help with the video model's worst false alarms
  (birds, debris). A fused audio and video alert is the natural next step. Some audio-bearing
  source clips are listed in `data/x_audio_urls.txt`.
- **Temporal cues.** Tracking detections across frames removes one-frame false alarms. A tracker
  alone cannot fix a detector that is consistently wrong, and it needs camera-motion compensation
  to reject static false positives such as lamps and trees.
- **Hard negatives from real video.** Mine birds, lamps, debris and small planes from real footage
  and add them to training, holding out some videos for testing.
- **More footage types.** Night, thermal, FPV and launch-rack video.
- **Re-measure the shipped model** on the held-out clips and on `real_images_fall26`.
- **Board deployment.** Verify the ONNX to TIDL path above, and check that 1280 px runs at the
  needed frame rate on the AM69A.
