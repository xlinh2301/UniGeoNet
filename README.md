# UniGeoNet

**UniGeoNet** (*Unified Geometric Network*) is a compact **$2.372\text{M}$-parameter** (`16.42` GFLOPs) three-task visual driving perception network that jointly performs vehicle object detection, drivable-area segmentation, and sub-pixel continuous lane field regression from a shared `ESPEncoderBackbone` with decoupled `CAAMNeck` / `SPPPANNeck` pathways and a `$68\text{k}$`-parameter stride-2 **`UniGeoHead`**.

Instead of rasterizing lane lines into fixed-thickness discrete foreground masks (`GT-2px` vs. `GT-8px`), `UniGeoNet` supervises continuous Gaussian centerness $\mathbf{H}$, sub-pixel normal offsets $\mathbf{O}$, and $C^\infty$ double-angle tangents $\mathbf{D} = (\cos 2\theta, \sin 2\theta)$ queried directly from float64 cubic B\'ezier annotations via KD-tree projection, then decodes arbitrary render widths ($w \in \{2.5, 6.0\}\text{ px}$) from a **single checkpoint** via vectorized GPU **Normal-NMS** (`0.894 ms` decode; `6.29 ms` / `159.0 FPS` compiled TorchInductor FP16).

---

## Repository Structure

```text
.
├── docs/                  # Manuscript LaTeX source, figures, plotting scripts & compiled PDF
├── manifests/             # SHA-256 locked BDD100K deduplication manifest (bdd100k_100k.lock.json)
└── source/
    ├── configs/           # Paper-aligned YAML configs (unigeonet*.yaml + matched baselines)
    ├── core/              # Registry, config inheritance loader, seeding, shared types
    ├── datasets/          # BDD100K locked loader, KD-tree B\'ezier targets, CULane/CurveLanes/TuSimple
    ├── engine/            # Training loop (AMP, EMA, cosine schedule) & evaluators
    ├── losses/            # UniGeoLoss, UniGeoDualLoss, YOLOv5DetLoss, Focal/Tversky, clDice, LaneAF
    ├── models/            # ESPEncoderBackbone, CAAMNeck, SPPPANNeck, UniGeoHead, UniGeoDualHead
    ├── tests/             # CPU unit & shape verification suite
    └── tools/             # Train, E0/Cross-Dataset eval, Grad-CAM, Chamfer/topology & FP16 runtime tools
```

---

## Installation

Python $\ge 3.10$ and PyTorch are required. Install core dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

Run all commands from `source/` with `PYTHONPATH=.`:

```bash
cd source
```

---

## Paper Model-to-Config Mapping

All variants reported in the manuscript map directly to configs inside `source/configs/`:

| Paper Name | Params | Config File | Role |
| :--- | :---: | :--- | :--- |
| **UniGeoNet (Canonical, 3-task)** | 2.372M | [`source/configs/unigeonet.yaml`](source/configs/unigeonet.yaml) | Main SOTA model (8 ep $\times$ 3,500) |
| **UniGeoNet + Dual** | 2.383M | [`source/configs/unigeonet_dual.yaml`](source/configs/unigeonet_dual.yaml) | Experiment II Cross-Dataset Co-Train ($H_{\text{all}}/H_{\text{ego}}$) |
| **UniGeoNet + PAN-$C_2$** | 2.451M | [`source/configs/unigeonet_pan_c2.yaml`](source/configs/unigeonet_pan_c2.yaml) | Anchor-free PAN-$C_2$ ablation |
| **UniGeoNet + Mixer** | 3.603M | [`source/configs/unigeonet_mixer.yaml`](source/configs/unigeonet_mixer.yaml) | Linear Global Mixer ablation |
| **UniGeoNet + Mixer (HiRes)** | 3.603M | [`source/configs/unigeonet_mixer_hires.yaml`](source/configs/unigeonet_mixer_hires.yaml) | High-res $448\times 768$ fine-tune ablation |
| **UniGeoNet + DWConv** | 3.827M | [`source/configs/unigeonet_dwconv.yaml`](source/configs/unigeonet_dwconv.yaml) | Depthwise-residual replacement ablation |
| **UniGeoNet + Dual + Mixer** | 3.603M | [`source/configs/unigeonet_dual_mixer.yaml`](source/configs/unigeonet_dual_mixer.yaml) | Cross-dataset + Mixer reference ablation |
| **UniGeoNet (1T)** | 0.756M | [`source/configs/unigeonet_1t.yaml`](source/configs/unigeonet_1t.yaml) | Single-task CULane specialist ablation |
| **UniGeoNet (3 ep)** | 2.372M | [`source/configs/unigeonet_3ep.yaml`](source/configs/unigeonet_3ep.yaml) | Matched 3-ep schedule ablation |
| **UniGeoNet (1T-S1)** | 0.745M | [`source/configs/unigeonet_s1.yaml`](source/configs/unigeonet_s1.yaml) | Frozen-encoder geometric head study |
| **UniGeoNet (1T-S1, No-Dir)** | 0.745M | [`source/configs/unigeonet_s1_nodir.yaml`](source/configs/unigeonet_s1_nodir.yaml) | Direction field ($\mathbf{D}$) ablation |
| **UniGeoNet (1T-S1, No-Off)** | 0.745M | [`source/configs/unigeonet_s1_nooff.yaml`](source/configs/unigeonet_s1_nooff.yaml) | Sub-pixel offset ($\mathbf{O}$) ablation |
| **UniGeoNet (1T-S1, Stride 4)** | 0.743M | [`source/configs/unigeonet_s1_stride4.yaml`](source/configs/unigeonet_s1_stride4.yaml) | Output stride ($s=4$ vs. $s=2$) ablation |
| **Seg2px-S2-Skips** | 2.372M | [`source/configs/seg2px_s2_skips.yaml`](source/configs/seg2px_s2_skips.yaml) | Matched `feat_s4/s2` 2px pixel baseline |
| **Seg2px-S2-Skips + ClDice** | 2.372M | [`source/configs/seg2px_s2_skips_cldice.yaml`](source/configs/seg2px_s2_skips_cldice.yaml) | Matched pixel + `ClDiceLoss` baseline |
| **LaneAF-MTL** | 2.372M | [`source/configs/laneaf_mtl.yaml`](source/configs/laneaf_mtl.yaml) | Matched stride-2 HAF+VAF affinity baseline |
| **TriLiteNet-2px** | 2.350M | [`source/configs/trilitenet_2px.yaml`](source/configs/trilitenet_2px.yaml) | Fine-tuned 2px segmentation baseline |
| **TriLiteNet-2px-CoTrain** | 2.350M | [`source/configs/trilitenet_2px_cotrain.yaml`](source/configs/trilitenet_2px_cotrain.yaml) | Cross-dataset 1-ch pixel baseline |
| **Seg2px-Dual-CoTrain** | 2.372M | [`source/configs/seg2px_dual_cotrain.yaml`](source/configs/seg2px_dual_cotrain.yaml) | Cross-dataset 2-ch pixel + embed baseline |

---

## Training & Evaluation

### 1. Train Canonical UniGeoNet (BDD100K)
```bash
PYTHONPATH=. python tools/train.py --config configs/unigeonet.yaml --set seed=42
```

### 2. Unified BDD100K Protocol Evaluation (Experiment I)
Evaluates calibrated `IoU@2px`, `IoU@8px`, `Chamfer-F@2px`, Adverse Night/Rainy splits, Detection `AP`/`AP50`, and Drivable `mIoU`:
```bash
PYTHONPATH=. python tools/eval_protocol_e0.py \
  --config configs/unigeonet.yaml \
  --ckpt ../runs/unigeonet/best.pt
```

### 3. Cross-Dataset Evaluation (Experiment II: CULane, CurveLanes, TuSimple)
```bash
PYTHONPATH=. python tools/eval_unigeo_poly.py \
  --config configs/unigeonet_dual.yaml \
  --ckpt ../runs/unigeonet_dual/best.pt \
  --dataset all --split test --aspect-mode crop_letterbox --heat-key heat_ego_logits --use-embed
```

### 4. Grad-CAM & Visual Diagnostics
```bash
PYTHONPATH=. python ../docs/figures/plot_gradcam_heatmaps.py
PYTHONPATH=. python ../docs/figures/plot_qualitative.py
PYTHONPATH=. python ../docs/figures/plot_failure_cases.py
PYTHONPATH=. python ../docs/figures/plot_cross_qualitative.py
```

### 5. Unit Tests
```bash
PYTHONPATH=. python -m pytest tests/test_unigeo.py tests/test_sublane.py -q
```

---

## Pretrained Checkpoints & Checksums

Trained checkpoints (canonical three-seed `UniGeoNet`, `UniGeoNet + Dual`, ablations, and matched baselines) along with SHA-256 verification sums are available directly via the individual file links below:
- [`UniGeoNet_checkpoints.tar` (285.5 MB)](https://drive.google.com/file/d/1YWopkMlvRXI9eq4emgzrc2GYv4e88nkL/view?usp=sharing)
- [`SHA256SUMS_checkpoints.txt`](https://drive.google.com/file/d/1IDYo1Y6rCVIJVafBpVM8Z2mqMnhwyrCr/view?usp=sharing)
