# Shahed Detection Dashboard

Review interface for the detector. It opens a local video, runs the final model
(`models/shahed_n_fall26/`, 1280 px) through a small Flask backend, draws the detection boxes,
collects review notes, and exports the review as JSON or CSV. It starts empty: values appear only
after a real video or a real detections JSON is loaded.

| file | what |
|---|---|
| `index.html`, `app.js`, `styles.css` | front end |
| `server.py` | backend (serves only the three files above, plus `/api/*`) |
| `run_inference.py` | runs a model over a video and writes the detections JSON |
| `requirements.txt` | `ultralytics`, `opencv-python`, `flask` |

## Run it

From the repository root:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r dashboard/requirements.txt
USE_SLURM=0 python dashboard/server.py
```

Open <http://127.0.0.1:5000/>, click **Open video**, set the confidence threshold, click
**Run model**. The default threshold is 0.7, which gives a clean demo but hides weaker detections.
Lower it if detections look sparse.

Generated detections JSON is written to `outputs/detections/` (ignored by git).

On the SMU cluster, leave out `USE_SLURM=0` and the backend runs inference on a GPU node with `srun`
(`SLURM_PARTITION` and `SLURM_TIME` override the defaults).

## Run inference without the dashboard

```bash
python dashboard/run_inference.py \
  --model models/shahed_n_fall26/weights/shahed_n_fall26.pt \
  --video clip.mp4 --out-json outputs/detections/clip.json --conf 0.25
```

The dashboard can open the resulting JSON directly.

For the free Flask hosting setup, deployment steps, and hosted video checks, see
[`HOSTING.md`](../HOSTING.md).
