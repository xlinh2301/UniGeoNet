# UniGeoNet

**UniGeoNet** is a compact **$2.372\text{M}$-parameter** (`16.42` GFLOPs at `384×640`) three-task driving perception network for vehicle detection, drivable-area segmentation, and continuous geometric lane reconstruction. It shares a `DepthwiseESP` encoder with decoupled `PCAA` / `SPP-PAN` necks and replaces the binary lane mask head with a **$56.9\text{k}$-parameter** stride-2 **Geometric Lane Head**.

Instead of fixed-width binary masks, `UniGeoNet` regresses a five-channel continuous field $\{C, \mathbf{O}, \mathbf{T}\}$ of centerline confidence, Voronoi sub-pixel offsets, and $180^\circ$-periodic axial tangents $(\cos 2\theta, \sin 2\theta)$ directly from `float64` vector curves. At inference, GPU **Normal-direction NMS** and tangent-segment rendering reconstruct multiple stroke widths (e.g., $w \in \{2.5, 6.0\}\text{ px}$, corresponding to $5$ and $12\text{ px}$ at $720\text{p}$) from a **single trained checkpoint** (`0.894 ms` GPU decode+render; `6.29 ms` / `159.0 FPS` TorchInductor FP16).

> **Note:** This repository contains **experimental code, split/lock manifests, evaluation configs, and UniGeoNet proposal checkpoints only** (no LaTeX or PDF manuscript files).

---

## Repository Structure

```text
.
├── manifests/             # SHA-256 locked BDD100K/TuSimple deduplication & split manifests
├── pretrained/            # Verified UniGeoNet proposal checkpoints + SHA256SUMS.txt
└── source/
    ├── configs/           # Reproducible YAML configs (unigeonet*.yaml + matched baselines)
    ├── core/              # Registry, config inheritance loader, seeding, shared types
    ├── datasets/          # BDD100K locked loader, KD-tree Bézier targets, CULane/CurveLanes/TuSimple
    ├── engine/            # Training loop (AMP, EMA, cosine schedule) & evaluators
    ├── losses/            # Lane geometric loss, YOLOv5DetLoss, Focal/Tversky, clDice, LaneAF
    ├── models/            # ESPEncoderBackbone, CAAMNeck, SPPPANNeck, Geometric & Dual Lane Heads
    ├── tests/             # CPU unit & shape verification suite
    └── tools/             # Train, BDD100K E0, topology, CULane, and FP16 runtime scripts
```

---

## Installation

Python $\ge 3.10$ and PyTorch are required:

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

Run all commands below from `source/` with `PYTHONPATH=.`:

```bash
cd source
```

---

## Locked Data Splits & Manifests

All BDD100K experiments use the identical deduplicated, session-clustered split manifest in [`manifests/`](manifests/):
- [`manifests/bdd100k_100k.lock.json`](manifests/bdd100k_100k.lock.json) — SHA-256 lock metadata ($29$ removed duplicate/overlap frames; $0$ shared clip IDs across splits)
- [`manifests/bdd100k_100k_manifest.csv`](manifests/bdd100k_100k_manifest.csv) — $69{,}978$ train / $9{,}996$ val / $19{,}997$ test frames
- [`manifests/tusimple.lock.json`](manifests/tusimple.lock.json) & [`manifests/tusimple_manifest.csv`](manifests/tusimple_manifest.csv)

BDD100K images and official 2018 lane JSON labels are obtained directly from UC Berkeley BDD100K. CULane and CurveLanes follow their official benchmark releases.

---

## Proposal Checkpoints (Included in `pretrained/`)

Verified directly by [`pretrained/SHA256SUMS.txt`](pretrained/SHA256SUMS.txt) (`sha256sum -c SHA256SUMS.txt`):

| File | Variant | Params | Config (`source/configs/`) |
| :--- | :--- | :---: | :--- |
| `pretrained/unigeonet_canonical_seed42.pt` | **UniGeoNet** (3-task, seed 42) | 2.372M | [`unigeonet.yaml`](source/configs/unigeonet.yaml) |
| `pretrained/unigeonet_canonical_seed43.pt` | **UniGeoNet** (3-task, seed 43) | 2.372M | [`unigeonet.yaml`](source/configs/unigeonet.yaml) |
| `pretrained/unigeonet_canonical_seed44.pt` | **UniGeoNet** (3-task, seed 44) | 2.372M | [`unigeonet.yaml`](source/configs/unigeonet.yaml) |
| `pretrained/unigeonet_dual_seed42.pt` | **UniGeoNet-Dual** (3-task co-train, seed 42) | 2.383M | [`unigeonet_dual.yaml`](source/configs/unigeonet_dual.yaml) |
| `pretrained/unigeonet_dual_seed43.pt` | **UniGeoNet-Dual** (3-task co-train, seed 43) | 2.383M | [`unigeonet_dual.yaml`](source/configs/unigeonet_dual.yaml) |
| `pretrained/unigeonet_dual_seed44.pt` | **UniGeoNet-Dual** (3-task co-train, seed 44) | 2.383M | [`unigeonet_dual.yaml`](source/configs/unigeonet_dual.yaml) |
| `pretrained/unigeonet_1t_culane.pt` | **UniGeoNet-1T** (CULane specialist) | 0.756M | [`unigeonet_1t.yaml`](source/configs/unigeonet_1t.yaml) |
| `pretrained/unigeonet_s1.pt` | **UniGeoNet-$S_1$** (1-task ablation) | 0.745M | [`unigeonet_s1.yaml`](source/configs/unigeonet_s1.yaml) |

Additional baseline and ablation archives (`PixelHead`, `TriLiteNet-2px`, `LaneAF-MTL`, and public reference weights):
- [`UniGeoNet_checkpoints.tar` (285.5 MB)](https://drive.google.com/file/d/1YWopkMlvRXI9eq4emgzrc2GYv4e88nkL/view?usp=sharing)
- [`SHA256SUMS_checkpoints.txt`](https://drive.google.com/file/d/1IDYo1Y6rCVIJVafBpVM8Z2mqMnhwyrCr/view?usp=sharing)

---

## Model-to-Config Mapping

| Model Name | Params | Config File | Role |
| :--- | :---: | :--- | :--- |
| **UniGeoNet (Canonical, 3-task)** | 2.372M | [`source/configs/unigeonet.yaml`](source/configs/unigeonet.yaml) | Main 8-stage × 3,500-step model |
| **UniGeoNet-Dual** | 2.383M | [`source/configs/unigeonet_dual.yaml`](source/configs/unigeonet_dual.yaml) | Cross-dataset co-training ($C_{\text{all}}/C_{\text{ego}}$) |
| **UniGeoNet-1T** | 0.756M | [`source/configs/unigeonet_1t.yaml`](source/configs/unigeonet_1t.yaml) | Single-task CULane fine-tuned specialist |
| **UniGeoNet-3ep** | 2.372M | [`source/configs/unigeonet_3ep.yaml`](source/configs/unigeonet_3ep.yaml) | Legacy 3-stage control |
| **UniGeoNet-$S_1$** | 0.745M | [`source/configs/unigeonet_s1.yaml`](source/configs/unigeonet_s1.yaml) | Single-task geometric field ablation |
| **UniGeoNet-$S_1$ (No-Dir)** | 0.745M | [`source/configs/unigeonet_s1_nodir.yaml`](source/configs/unigeonet_s1_nodir.yaml) | Tangent field ($\mathbf{T}$) ablation |
| **UniGeoNet-$S_1$ (No-Off)** | 0.745M | [`source/configs/unigeonet_s1_nooff.yaml`](source/configs/unigeonet_s1_nooff.yaml) | Sub-pixel offset ($\mathbf{O}$) ablation |
| **UniGeoNet-$S_1$ (Stride 4)** | 0.743M | [`source/configs/unigeonet_s1_stride4.yaml`](source/configs/unigeonet_s1_stride4.yaml) | Stride ($s=4$ vs. $s=2$) ablation |
| **PixelHead (3-stage)** | 2.372M | [`source/configs/seg2px_s2_skips.yaml`](source/configs/seg2px_s2_skips.yaml) | Matched `feat_s4/s2` 2 px pixel baseline |
| **PixelHead-8ep (3-seed)** | 2.372M | [`source/configs/rev/pixelhead_8ep_s42.yaml`](source/configs/rev/pixelhead_8ep_s42.yaml) | 8-stage pixel baseline (`s42/s43/s44`) |
| **PixelHead+clDice** | 2.372M | [`source/configs/seg2px_s2_skips_cldice.yaml`](source/configs/seg2px_s2_skips_cldice.yaml) | Pixel + `ClDiceLoss` baseline |
| **LaneAF-MTL** | 2.372M | [`source/configs/laneaf_mtl.yaml`](source/configs/laneaf_mtl.yaml) | Stride-2 HAF+VAF affinity baseline |
| **TriLiteNet-2px (3-stage)** | 2.350M | [`source/configs/trilitenet_2px.yaml`](source/configs/trilitenet_2px.yaml) | Plain 2 px segmentation baseline |
| **TriLiteNet-2px-8ep (3-seed)** | 2.350M | [`source/configs/rev/trilitenet2px_8ep_s42.yaml`](source/configs/rev/trilitenet2px_8ep_s42.yaml) | 8-stage plain 2 px baseline (`s42/s43/s44`) |
| **TriLiteNet-2px-CoTrain** | 2.350M | [`source/configs/trilitenet_2px_cotrain.yaml`](source/configs/trilitenet_2px_cotrain.yaml) | Cross-dataset 1-ch pixel baseline |
| **PixelHead-Dual** | 2.372M | [`source/configs/seg2px_dual_cotrain.yaml`](source/configs/seg2px_dual_cotrain.yaml) | Cross-dataset 2-ch pixel + embed baseline |

---

## Reproducing Training & Evaluation

### 1. Train Canonical UniGeoNet (BDD100K)
```bash
PYTHONPATH=. python tools/train.py --config configs/unigeonet.yaml --set seed=42
```

### 2. Evaluate BDD100K (`IoU@2px`, `IoU@8px`, `Chamfer-F@2px`, Det AP, DA mIoU)
```bash
PYTHONPATH=. python tools/eval_protocol_e0.py \
  --config configs/unigeonet.yaml \
  --ckpt ../pretrained/unigeonet_canonical_seed42.pt
```

### 3. Evaluate CULane Test
```bash
PYTHONPATH=. python tools/eval_unigeo_poly.py \
  --config configs/unigeonet_dual.yaml \
  --ckpt ../pretrained/unigeonet_dual_seed42.pt \
  --dataset culane --split test --aspect-mode crop_letterbox --heat-key heat_ego_logits --use-embed
```

### 4. Unit Tests
```bash
PYTHONPATH=. python -m pytest tests/test_unigeo.py tests/test_sublane.py -q
```
