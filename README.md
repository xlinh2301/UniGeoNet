<h1 align="center">UniGeoNet: Continuous Geometric Lane Representation for Lightweight Multi-Task Driving Perception</h1>

<p align="center">
  <a href="#models"><img alt="Checkpoints" src="https://img.shields.io/badge/Checkpoints-8%20Proposal%20Weights-ffd21e"></a>
  <a href="LICENSE"><img alt="License" src="https://img.shields.io/badge/License-Apache%202.0-1f6feb"></a>
  <a href="#data--locked-splits"><img alt="BDD100K Split" src="https://img.shields.io/badge/BDD100K-SHA--256%20Locked%20Split-2ea44f"></a>
</p>

![UniGeoNet overall multi-task architecture](assets/architecture.png)

UniGeoNet is a compact 2.372M-parameter (16.42 GFLOPs at 384×640) three-task driving perception network for vehicle detection, drivable-area segmentation, and continuous geometric lane reconstruction. Built on a shared DepthwiseESP encoder with decoupled PCAA and SPP-PAN necks, it replaces fixed-width binary lane masks with a 56.9k-parameter stride-2 Geometric Lane Head predicting centerline confidence *C*, Voronoi sub-pixel offsets **O**, and 180°-periodic axial tangents **T** = (cos 2θ, sin 2θ) directly from `float64` vector curves. At inference, GPU Normal-direction NMS and tangent-segment rendering reconstruct multiple stroke widths (e.g., *w* = 2.5 px and *w* = 6.0 px, corresponding to 5 and 12 px at 720p) from one trained checkpoint (0.894 ms GPU decode + render; 6.29 ms / 159.0 FPS TorchInductor FP16).

This repository contains the training, evaluation, topology, and runtime-benchmarking code, SHA-256 locked split manifests (`manifests/`), and verified UniGeoNet proposal checkpoints (`pretrained/`). Raw datasets are not distributed, and LaTeX/PDF manuscript files are intentionally omitted to keep the release source-only.

## Getting started

Install Python 3.10+ with PyTorch and clone this repository:

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

To verify checkpoint integrity and run the unit test suite (no dataset or GPU required):

```bash
cd pretrained && sha256sum -c SHA256SUMS.txt && cd ..
cd source && PYTHONPATH=. python -m pytest tests/test_unigeo.py tests/test_sublane.py -q
```

## Models

All BDD100K test metrics below are micro corpus scores on the deduplicated 19,997-frame locked test set at 384×640, using border-corrected `IoU@8px` (cropping the 12 px letterbox pad before morphological dilation in `source/tools/eval_protocol_e0.py`). Mean ± SD is reported over three seeds (`42, 43, 44`).

| Variant | Config (`source/configs/`) | Params | GFLOPs | BDD100K IoU@2px (%) | BDD100K IoU@8px (%) | BDD100K CF@2px (%) | Checkpoints |
|:---|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| **UniGeoNet-8ep (Canonical, 3-seed)** | `unigeonet.yaml` | 2.372M | 16.42 | **31.04 ± 0.10** | **59.09 ± 0.11** | **63.93 ± 0.26** | `pretrained/unigeonet_canonical_seed{42,43,44}.pt` |
| **UniGeoNet-S1 (1-task ablation)** | `unigeonet_s1.yaml` | 0.745M | 12.82 | 29.75 | 57.03 | 62.12 | `pretrained/unigeonet_s1.pt` |
| PixelHead (skips, 3 ep) | `seg2px_s2_skips.yaml` | 2.372M | 16.41 | 29.07 | 54.77 | 55.66 | Drive archive |
| PixelHead-8ep (skips, ext, 3-seed) | `rev/pixelhead_8ep_s42.yaml` | 2.372M | 16.41 | 27.93 ± 0.19 | 43.70 ± 0.43 | 57.26 ± 0.18 | Drive archive |
| TriLiteNet-2px-8ep (ext, 3-seed) | `rev/trilitenet2px_8ep_s42.yaml` | 2.350M | 15.37 | 26.46 ± 0.06 | 46.30 ± 0.19 | 49.42 ± 0.07 | Drive archive |

Cross-dataset CULane Test F1 (34,680 frames, 384×640 crop-letterbox, official 30 px Hungarian protocol):

| Variant | Config (`source/configs/`) | Params | CULane Test F1 (%) | Checkpoints |
|:---|:---|:---:|:---:|:---:|
| **UniGeoNet-Dual (3-task co-train, 3-seed)** | `unigeonet_dual.yaml` | 2.383M | 69.64 ± 0.16 | `pretrained/unigeonet_dual_seed{42,43,44}.pt` |
| **UniGeoNet-1T Specialist** | `unigeonet_1t.yaml` | 0.756M | **72.71** | `pretrained/unigeonet_1t_culane.pt` |

The 8 proposal checkpoints are included directly under `./pretrained/` and verified by [`pretrained/SHA256SUMS.txt`](pretrained/SHA256SUMS.txt). Additional baseline, ablation, and public reference archives are hosted on Google Drive:
- [`UniGeoNet_checkpoints.tar` (285.5 MB)](https://drive.google.com/file/d/1YWopkMlvRXI9eq4emgzrc2GYv4e88nkL/view?usp=sharing)
- [`SHA256SUMS_checkpoints.txt`](https://drive.google.com/file/d/1IDYo1Y6rCVIJVafBpVM8Z2mqMnhwyrCr/view?usp=sharing)

## Data & Locked Splits

All BDD100K experiments use the identical deduplicated, session-clustered split manifest in [`manifests/`](manifests/):
- [`manifests/bdd100k_100k.lock.json`](manifests/bdd100k_100k.lock.json) — SHA-256 lock metadata (29 duplicate or cross-split frames removed; 0 shared clip IDs across splits)
- [`manifests/bdd100k_100k_manifest.csv`](manifests/bdd100k_100k_manifest.csv) — 69,978 train / 9,996 val / 19,997 test frames
- [`manifests/tusimple.lock.json`](manifests/tusimple.lock.json) and [`manifests/tusimple_manifest.csv`](manifests/tusimple_manifest.csv)

Obtain BDD100K images and official 2018 lane JSON labels directly from UC Berkeley BDD100K. CULane and CurveLanes follow their official benchmark releases.

## Training & Evaluation

Run all commands below from `source/` with `PYTHONPATH=.`:

- **Train canonical UniGeoNet (BDD100K):**

```bash
PYTHONPATH=. python tools/train.py --config configs/unigeonet.yaml --set seed=42
```

- **Evaluate BDD100K (`IoU@2px`, border-corrected `IoU@8px`, `Chamfer-F@2px`, Det AP, DA mIoU):**

```bash
PYTHONPATH=. python tools/eval_protocol_e0.py \
  --config configs/unigeonet.yaml \
  --ckpt ../pretrained/unigeonet_canonical_seed42.pt
```

- **Evaluate topology & 2 px-normalized double-line separation (`n = 2,000` test frames):**

```bash
PYTHONPATH=. python tools/eval_topology_metrics.py --help
PYTHONPATH=. python tools/eval_doubleline_fair.py --help
```

- **Evaluate CULane Test (and fair structure-tensor pixel-head decoder check):**

```bash
PYTHONPATH=. python tools/eval_unigeo_poly.py \
  --config configs/unigeonet_dual.yaml \
  --ckpt ../pretrained/unigeonet_dual_seed42.pt \
  --dataset culane --split test --aspect-mode crop_letterbox --heat-key heat_ego_logits --use-embed
PYTHONPATH=. python tools/eval_culane_fair_decoder.py --help
```

- **Run fast ablation & audit checks** (fixed-axis NMS, post-hoc thinning/structure-tensor NMS on PixelHead, expanded calibration grid, and official split overlap audit):

```bash
PYTHONPATH=. python tools/eval_peer_review_fast.py --help
```

## Repository Structure

```text
.
├── LICENSE                # Apache License 2.0
├── CITATION.bib           # BibTeX entry
├── requirements.txt       # Python dependencies
├── assets/                # Architecture overview figure for README
├── manifests/             # SHA-256 locked BDD100K & TuSimple split manifests
├── pretrained/            # 8 verified UniGeoNet proposal checkpoints + SHA256SUMS.txt
└── source/
    ├── configs/           # Reproducible YAML configs (unigeonet*.yaml + matched baselines)
    ├── core/              # Registry, config loader, seeding, shared types
    ├── datasets/          # BDD100K locked loader, KD-tree Bézier targets, CULane/CurveLanes/TuSimple
    ├── engine/            # Training loop (AMP, EMA, cosine schedule) & evaluators
    ├── losses/            # Geometric lane loss, YOLOv5DetLoss, Focal/Tversky, clDice, LaneAF
    ├── models/            # ESPEncoderBackbone, CAAMNeck, SPPPANNeck, Geometric & Dual Lane Heads
    ├── tests/             # CPU unit & shape verification suite
    └── tools/             # Training, E0, topology, CULane, fair-decoder, and latency scripts
```

## Citation

```bibtex
@article{unigeonet2026,
  title   = {UniGeoNet: Continuous Geometric Lane Representation for Lightweight Multi-Task Driving Perception},
  author  = {Nguyen, Linh Xuan and Le, Tuong},
  journal = {HUTECH University Technical Manuscript},
  year    = {2026}
}
```

## License

This project is released under the [Apache 2.0 License](LICENSE).
