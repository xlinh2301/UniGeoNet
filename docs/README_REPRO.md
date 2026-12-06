# Reproducibility & Verification Guide — UniGeoNet

## 1. Environment
Run all training, evaluation, benchmarking, and test commands from `source/` with `PYTHONPATH=.`:
```bash
cd source
PYTHONPATH=. python -m pytest tests/test_unigeo.py tests/test_sublane.py -q
```

## 2. Deduplicated Zero-Leakage Data Protocol
- **Manifest:** `manifests/bdd100k_100k_manifest.csv` + `manifests/bdd100k_100k.lock.json` (removes overlap and near-duplicates between BDD100K 100k train/val and 10k eval splits).
- **Splits:** Train (`8×3,500`, `bs=16`), Calibration Val (`n=2,000` prefix of val), Unseen Val (`n=7,996`), Full Val (`n=9,996`, including `3,928` Night and `737` Rainy), and Held-Out `locked_test` (`n=5,000`).
- **Cross-Dataset (Strict Zero Test Leakage):**
  - Co-trained models (`UniGeoNet + Dual`, `TriLiteNet-2px-CoTrain`, `Seg2px-Dual-CoTrain`) are threshold-calibrated ONLY on `culane/list/val_gt.txt` (`9,675` frames) and evaluated untouched on `culane/list/test.txt` (`34,680` frames), `curvelanes/full/Curvelanes/valid/valid.txt` (`20,000` frames), and `tusimple/full/TUSimple/test_label.json` (`2,782` zero-shot highway clips).
  - External sets not hosted locally (e.g., LLAMAS) are outside the evaluation suite; all four staged public benchmarks (BDD100K, CULane, CurveLanes, TuSimple) are evaluated end-to-end.

## 3. Core Commands
- **Train `UniGeoNet` (seeds 42, 43, 44):**
  ```bash
  PYTHONPATH=. python tools/train.py --config configs/unigeonet.yaml --set seed=42
  ```
- **Unified BDD100K Protocol (`Calibrated IoU + Chamfer-F + Night/Rainy`):**
  ```bash
  PYTHONPATH=. python tools/eval_protocol_e0.py --out ../runs/bdd_unigeonet_3seeds.json --batch-size 16
  ```
- **Batch=1 Clean-GPU Latency & Module Breakdown:**
  ```bash
  PYTHONPATH=. python tools/bench_q1_latency.py
  ```
- **Empirical Width-Invariance Sweep (`w in [1.5..8.0]`):**
  ```bash
  PYTHONPATH=. python tools/eval_width_invariance.py --n-imgs 1000
  ```
- **Task Gradient Conflict Diagnostic:**
  ```bash
  PYTHONPATH=. python tools/grad_conflict.py --config configs/unigeonet.yaml --ckpt ../runs/unigeonet/best.pt --n-batches 16 --tag unigeonet
  ```
