# shahed_n_fall26

The final model: YOLOv8n, classes `0 not`, `1 shahed`, 1280 px, 60 epochs.
Based on the v7i iteration. It was trained as `final_v7i_n_1280_e60`, so that name appears in
`args.yaml` and in older logs. Trained on `final_fall26` (formerly `final_v7i`).

- `weights/shahed_n_fall26.pt`: the shipped checkpoint (was `last.pt`)
- `weights/shahed_n_fall26.onnx`: export for the TI board (was `last.onnx`)
- `weights/best.pt`, `best_shahed.pt`: other checkpoints from the same run, not used
- The metrics in `results.csv` and the `test_*` folders are validation metrics on frames the
  model trained on. See the repo README for the held-out evaluation.
