# Action Plan — HOI_AML_2026 Project

> **Title:** *Estimating Poses of Hands Interacting with Objects Using Transformers*  
> **Course:** Advanced Machine Learning (A.Y. 2026/27 — Politecnico di Torino, VANDAL Lab)  
> **TA:** Stephany Ortuño (Weekly online meeting: Wednesdays 17:00–18:00 — `https://meet.google.com/haq-dbod-cpp`)  
> **Reference Paper:** HaMeR — *Reconstructing Hands in 3D with Transformers* (Pavlakos et al., CVPR 2024)  
> **Team:** 4 members  
> **Compute Strategy (Hardware-Agnostic):** The codebase runs without code changes on the **PoliTO HPC Cluster** (`--profile cluster_hpc`), a **local GPU PC** (e.g., RTX 3070 8 GB / 16 GB RAM, `--profile local_3070`), or **Google Colab / Kaggle** (`--profile colab_t4`) via `configs/base.yaml` and environment variables (`DEXYCB_DIR`, `MANO_DIR`, `HAMER_CKPT_DIR`).

---

## 0. Key Project Constraints & Course Methodology (Specs, Q&A, Labs)

Before starting, every team member must be aligned on the requirements verified from the course materials:

1. **Methodology taught in the course Labs (`Docs/Labs`):**
   - **Labs 1 & 2:** Custom `torch.utils.data.Dataset` (`__init__`, `__len__`, `__getitem__`), `DataLoader`, separate `torchvision.transforms` for `train` vs `val`/`test`, modular `nn.Module` architectures, explicit `train_loop` / `val_loop`, weight saving via `torch.save(model.state_dict(), ...)`.
   - **Lab 3 (Official Project Skeleton):** Standard layout with `checkpoints/`, `data/`, `dataset/`, `models/`, `utils/`, `train.py`, `eval.py`, `requirements.txt`, `.gitignore`. Experiment tracking via **Weights & Biases (`wandb`)**, isolated virtual environment (`venv`/`conda`), small incremental Git commits. **STRICT RULE: never push datasets or checkpoints to GitHub!**
   - **Lab 4 (Experimental Hygiene):** Tune all hyperparameters (`lr`, `batch_size`, `weight_decay`, architecture, loss weights) **strictly on Train + Validation**; evaluate on the **Test Set only once at the end** for the final report tables.
   - **Labs 5 & 6 (Transfer Learning & ViT):** Reuse a pretrained Vision Transformer backbone frozen (`requires_grad = False`) with specialized downstream prediction heads.
2. **Confirmations already received from the TA (`Docs/Q&A.txt`):**
   - **Active Object:** Defined using **3D mesh-to-mesh distance** (hand mesh vs. object mesh) with a threshold of **2–5 mm**.
   - **80 / 10 / 10 Split:** Performed **by video (sequence)** on the provided dataset (`20200709-subject-01.tar.gz`) to prevent frame-level data leakage.
   - **Data Augmentation:** Applied **only to the training split**.
   - **Camera Calibration:** Download the `calibration/` folder from the original DexYCB dataset (`https://dex-ycb.github.io/`).
3. **Selected Extension (simplest, fastest, and compatible with any GPU):**
   - **Contact Pose Estimation (`ContactNet`)** — Ref. [8]: keeps the HOI model trained in Part 3 completely frozen and trains a lightweight MLP head predicting contact across the 778 MANO vertices, reusing the **exact same 3D mesh-to-mesh distance pipeline ($\le 5$ mm)** already built in Part 1 for Active Object filtering.

---

## 1. Repository Structure (Aligned with Lab 3)

Our repository follows the official **Lab 3** template (`lab-project-skeleton`), cleanly organized to support all 4 project phases and parallel development across 4 teammates:

```text
HOI_AML_2026/
├── ACTION_PLAN.md              # This shared roadmap
├── README.md                   # Setup, asset download instructions, and reproduction commands
├── requirements.txt            # Portable Python dependencies
├── .gitignore                  # CRITICAL: excludes dataset, .tar.gz, checkpoints, wandb, venv
│
├── Docs/                       # Course docs (Docs/dataset/ is gitignored!)
│   ├── Labs/
│   ├── Reference papers/
│   ├── Q&A.txt
│   ├── TA_QUESTIONS.md         # Open questions prepared for TA Stephany Ortuño
│   └── dataset/                # [GITIGNORED] Raw archive 20200709-subject-01.tar.gz
│
├── configs/                    # Experiment YAML configs + committed deterministic splits
│   ├── base.yaml               # Hardware-agnostic config & profiles (local_3070, colab_t4, cluster_hpc)
│   ├── splits/                 # train_seqs.json, val_seqs.json, test_seqs.json (COMMITTED!)
│   ├── hamer_eval.yaml
│   ├── hoi_baseline.yaml
│   ├── hoi_improved.yaml
│   └── contact_net.yaml
│
├── dataset/                    # [GITIGNORED] Extracted dataset & external 3D assets
│   ├── dexycb/
│   │   ├── 20200709-subject-01/    # Extracted from 20200709-subject-01.tar.gz (~12 GB)
│   │   ├── calibration/            # From original DexYCB (intrinsics, extrinsics, MANO betas)
│   │   └── models/                 # From original DexYCB (20 YCB 3D .obj meshes)
│   ├── mano/                       # MANO_RIGHT.pkl, MANO_LEFT.pkl (from mano.is.tue.mpg.de)
│   └── cache/                      # Optional cached ViT-H features / parquet index
│
├── checkpoints/                # [GITIGNORED] Pretrained HaMeR & trained model weights (.pth)
│
├── data/                       # PyTorch Dataset, DataLoader, transforms & preprocessing
│   ├── __init__.py
│   ├── dexycb_dataset.py       # DexYCBHOIDataset (RGB, Depth, MANO, 6D obj, bbox, intrinsics)
│   ├── transforms.py           # Hand-centered crop, left->right flip, ColorJitter, GaussianBlur
│   └── active_object.py        # Preprocessing: 3D hand-object mesh distance (2-5 mm) & contact maps
│
├── models/                     # PyTorch architectures (nn.Module)
│   ├── __init__.py
│   ├── hamer_wrapper.py        # Interface to HaMeR (ViT-H backbone + Transformer Decoder + MANO)
│   ├── hoi_net.py              # Part 3: Frozen ViT-H + pooling/proj + 2 Hand Heads + Object Head
│   ├── contact_net.py          # Part 4: Frozen HOI + MLP Contact Head (778 logits)
│   └── losses.py               # Multi-task HOI loss (mesh, joints, obj trans/quat, rel trans) + BCE/Focal
│
├── utils/                      # Shared utility modules
│   ├── __init__.py
│   ├── config.py               # YAML loader + hardware profiles + env-var path expansion
│   ├── seed.py                 # Seeding (torch, numpy, random), device/AMP + W&B (online/offline)
│   ├── metrics.py              # All 10 metrics (MPVPE..AUCJ, ADD, PD) + Precision/Recall/F1/IoU
│   ├── geometry.py             # Quaternions, rotations, 3D->2D projection, Procrustes alignment
│   ├── mano_utils.py           # DexYCB 51D PCA pose_m <-> 3D MANO vertices/joints conversion
│   └── visualization.py        # Inspection plots (Fig. 2), transparent mesh overlays alpha=0.65 (Fig. 4), contacts (Fig. 5)
│
├── scripts/                    # Standalone setup, preprocessing & inspection scripts
│   ├── check_env.py            # Phase 0 sanity check (Python, CUDA, packages, DexYCB/MANO/HaMeR assets)
│   ├── prepare_splits.py       # Generates 80/10/10 video split + active-contact index table
│   ├── inspect_dataset.py      # Generates Fig. 2-style plots & dataset statistics
│   └── cache_vit_features.py   # [Optional] Pre-extracts ViT-H features for rapid head/loss ablations
│
├── notebooks/                  # Lightweight Jupyter / Colab notebooks (inspection & Colab runner)
│   ├── 01_data_inspection.ipynb
│   └── colab_runner.ipynb
│
├── train.py                    # Unified training entrypoint (Part 2, Part 3, Part 4) + W&B
└── eval.py                     # Unified evaluation entrypoint + table export (Tables 1, 2, 3)
```

---

## 2. Verified Dataset Schema (`20200709-subject-01.tar.gz`)

The downloaded archive (`11.56 GB`) is **Subject 01** from DexYCB (10% of the full dataset):
- **Internal hierarchy:** `20200709-subject-01/<video_sequence>/<camera_serial>/`
  - **8 synchronized RealSense cameras** per sequence (`836212060125`, `839512060362`, `840412060917`, `841412060263`, `932122060857`, `932122060861`, `932122061900`, `932122062010`).
  - `meta.yml`: lists `serials`, `num_frames`, `extrinsics`, `ycb_ids`, `ycb_grasp_ind`, `mano_sides` (`right`/`left`), `mano_calib` (points to Subject 01 $\beta$ parameters in `calibration/`).
  - For each frame `XXXXXX`:
    - `color_XXXXXX.jpg`: RGB image (`480×640`).
    - `aligned_depth_to_color_XXXXXX.png`: 16-bit depth map in mm (`480×640`).
    - `labels_XXXXXX.npz`:
      - `seg` `(480, 640) uint8`: `0` = background, `1..21` = YCB object IDs, `255` = hand.
      - `pose_y` `(N_obj, 3, 4) float32`: object 6D poses `[R | t]` in camera coordinates (**meters**).
      - `pose_m` `(1, 51) float32`: MANO pose in DexYCB PCA space (`3` global orientation + `45` PCA components with `use_pca=True, flat_hand_mean=False` + `3` global translation in **meters**).
      - `joint_3d` `(1, 21, 3) float32`: 21 3D hand joints in **meters** (all `-1` when the hand is absent).
      - `joint_2d` `(1, 21, 2) float32`: 21 2D hand joints in pixels (note: joints can slightly exceed the `640×480` frame bounds).

> **Unit warning:** DexYCB stores 3D coordinates in **meters**, whereas **all evaluation metrics** (`MPVPE`, `MPJPE`, `ADD`, `PD`, `2–5 mm` thresholds, `AUC 0–50 mm`) are reported in **millimeters (`× 1000`)**.

---

## 3. Hardware-Agnostic Compute Strategy (HPC Cluster / Local PC / Colab)

We do not tie the project to a single machine: all paths use `pathlib.Path` with environment variable overrides (`DEXYCB_DIR`, `MANO_DIR`, `HAMER_CKPT_DIR`, `OUTPUT_DIR`), and compute settings are controlled via hardware profiles in `configs/base.yaml`. Switching between a local PC, the PoliTO HPC Cluster, or Colab requires only `--profile`:

| Profile (`--profile`) | Target Environment | `batch_size` × `grad_accum` | `num_workers` | AMP Precision | W&B Mode |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `cluster_hpc` | **PoliTO HPC Cluster** (V100/A100 32–80 GB, Linux/SLURM) | `64 × 1` | `6` | `bf16` (auto-fallback `fp16`) | `--wandb-offline` on air-gapped compute nodes |
| `colab_t4` | **Google Colab / Kaggle** (T4/P100 16 GB, Linux) | `32 × 1` | `2` | `fp16` | `online` |
| `local_3070` | **Local PC** (RTX 3070 8 GB, 16 GB RAM, Windows) | `16 × 2` (eff. 32) | `2` | `fp16` | `online` |
| `cpu_debug` | **Smoke test / quick debugging** (any laptop without GPU) | `4 × 1` | `0` | `fp32` | `--no-wandb` |

### Cross-platform engineering rules
1. **Dedicated Python virtual environment (never global Python):** Use **Python 3.10** (best compatibility with `HaMeR`, `smplx`, `trimesh`) with a CUDA-enabled PyTorch build matching the target machine. Always verify with `python scripts/check_env.py`.
2. **Mixed Precision & Gradient Accumulation:** Handled centrally in `utils/seed.py` -> identical effective batch size and convergence across 8 GB, 16 GB, and 80 GB GPUs.
3. **Part 2B (Training HaMeR — `ViT-H` ~630M params):** If PoliTO HPC Cluster access (32–80 GB VRAM) is available, full end-to-end fine-tuning runs comfortably; on 8–16 GB GPUs, use Transformer Decoder Head / LoRA fine-tuning (or `fp16` + gradient checkpointing + `AdamW8bit`).
4. **Part 3 (HOI Model — frozen `ViT-H`) & Part 4 (`ContactNet`):** Run efficiently on any GPU (including 8 GB VRAM) and allow broad hyperparameter sweeps on a cluster. Optional `ViT-H` feature caching speeds up rapid ablations on every machine.
5. **Memory discipline:** Lazy image loading from disk via a lightweight index file (`parquet`/`csv`, < 50 MB); never preload all images into RAM.

---

## 4. Phase-by-Phase Roadmap (Phases 0 → 5)

### PHASE 0 — Environment Setup, Git Safety & External Assets *(IN PROGRESS)*

**Phase 0 Checklist:**
- [x] **0.1 Create `.gitignore`** at repository root excluding `dataset/`, `Docs/dataset/`, `*.tar.gz`, `checkpoints/`, `wandb/`, `.venv/` *(DONE — 11.56 GB archive safely ignored!)*.
- [x] **0.2 Scaffold Lab 3 repository layout + hardware-agnostic config:** `configs/base.yaml`, `utils/config.py`, `utils/seed.py`, `scripts/check_env.py`, `train.py`, `eval.py`, `requirements.txt`, `README.md` *(DONE)*.
- [ ] **0.3 Ask the TA about PoliTO HPC Cluster access** (see `Docs/TA_QUESTIONS.md` #5) and set up a Python 3.10 + CUDA PyTorch virtual environment on the chosen compute target; verify with `python scripts/check_env.py`.
- [ ] **0.4 Configure Weights & Biases (`wandb`):** create a shared team project (`hoi-aml-2026`) and set `entity` in `configs/base.yaml`.
- [ ] **0.5 Extract Dataset & Download External Assets** (into `dataset/`, gitignored — or HPC scratch directory via `DEXYCB_DIR`):
  - Extract `Docs/dataset/20200709-subject-01.tar.gz` into `dataset/dexycb/` (~14 GB free disk space).
  - Download the two small missing archives from [DexYCB](https://dex-ycb.github.io/):
    1. `calibration.tar.gz` -> `dataset/dexycb/calibration/` (intrinsics, extrinsics, `mano.yml` betas).
    2. `models.tar.gz` -> `dataset/dexycb/models/` (20 YCB 3D `.obj` / `points.xyz` meshes).
  - Register for free (PoliTO academic account) on [MANO](https://mano.is.tue.mpg.de/) and download `MANO_RIGHT.pkl` & `MANO_LEFT.pkl` -> `dataset/mano/`.
  - Download pretrained [HaMeR](https://github.com/geopavlakos/hamer) code/checkpoint -> `checkpoints/hamer/`.
- [ ] **0.6 Team alignment on Labs & Q&A:** all 4 members review `Docs/Labs/Lab3_How_to_setup_a_project_from_scratch_AML_2026_27oct.pdf`, `Docs/Q&A.txt`, and bring `Docs/TA_QUESTIONS.md` to Wednesday's TA session.

**Phase 0 Definition of Done:** Clean repository pushed with `.gitignore` and Lab 3 structure, `python scripts/check_env.py` reports `[OK]` across packages and assets on the chosen compute environment, W&B team project connected.

---

### PHASE 1 — Data Inspection, Active Object, Splits & Metrics *(Mandatory Part 1)*

**Objectives:**
- [ ] **1.1 GT MANO Reconstruction (`utils/mano_utils.py`):** verify that reconstructing 778 vertices and 21 joints from `pose_m` (51D) + `betas` (`calibration/mano_*/mano.yml`) matches `joint_3d` in `labels_*.npz` (< 1 mm error!).
- [ ] **1.2 Active Object Identification & Contact Filtering (`data/active_object.py`):**
  - For each valid hand frame (`joint_3d != -1`), transform the target object mesh `ycb_ids[ycb_grasp_ind]` (and check scene objects) using `pose_y`.
  - Compute point-to-surface 3D Euclidean distances between the 778 hand vertices and the object triangle mesh (`trimesh` / `scipy.spatial.cKDTree`).
  - Mark frame as *active contact* if min distance $\le 5$ mm (TA-approved 2–5 mm threshold) and cache the 778-vertex binary contact mask (**reused directly in Part 4 `ContactNet`!**).
  - Handle/filter non-contact frames (per TA clarification) and report dataset statistics (total frames, retained frames, YCB object distribution, left/right hand balance).
- [ ] **1.3 Deterministic 80 / 10 / 10 Video Split (`scripts/prepare_splits.py`):**
  - Split sequences (`20200709_*`) 80% Train / 10% Val / 10% Test with a fixed seed, stratifying by `mano_sides` and `ycb_grasp_ind` where possible.
  - Save split manifests in `configs/splits/` and **commit them to Git** so every teammate uses the exact same split.
- [ ] **1.4 `DexYCBHOIDataset` & Data Augmentation (`data/dexycb_dataset.py`, `data/transforms.py`):**
  - Hand-centered square RGB crop (from `joint_2d` / `seg == 255` with margin to include the interacting object).
  - **Left-hand handling:** horizontally flip left-hand crops to HaMeR's canonical right-hand space (and un-flip 3D outputs during evaluation).
  - **Training-only augmentation:** `ColorJitter`, `GaussianBlur` (avoid random geometric crops/flips without updating intrinsics and 3D poses).
  - Return crop metadata (`bbox_center`, `bbox_scale`, `intrinsics K`) needed to beat the baseline in Part 3.
- [ ] **1.5 Visual Dataset Inspection (`scripts/inspect_dataset.py`):**
  - Generate **Figure 2**-style visualizations: RGB, Depth (mm), 2D/3D hand joints, and YCB 3D object axes/poses projected via camera intrinsics.
- [ ] **1.6 Certified Metrics Suite (`utils/metrics.py`):**
  - Implement and unit-test all 10 metrics in mm:
    - Vertices (778): `MPVPE`, `RRV`, `PAV`, `AUCV (0–50 mm)`
    - Joints (21): `MPJPE`, `RRJ`, `PAJ`, `AUCJ (0–50 mm)`
    - Object & Physics: `ADD`, `PD` (Penetration Depth)
  - Implement `Precision`, `Recall`, `F1-Score`, `IoU` for Part 4.

**Phase 1 Definition of Done:** Committed 80/10/10 splits, verified GT MANO (< 1 mm error), inspection figures ready for the report, stable `DataLoader`, unit-tested metrics suite.

---

### PHASE 2 — HaMeR Benchmark on DexYCB (`Table 1`) *(Mandatory Part 2)*

**Objectives:**
- [ ] **2.1 Evaluate `HaMeR-pretrained` (`eval.py`):**
  - Run pretrained HaMeR inference on DexYCB hand crops.
  - Map HaMeR crop camera translation back to DexYCB full-image camera space via intrinsics $K$ (and un-flip left hands).
  - Compute all 8 hand metrics (`MPVPE`, `RRV`, `PAV`, `AUCV`, `MPJPE`, `RRJ`, `PAJ`, `AUCJ`) -> populate `HaMeR-pretrained` row of **Table 1** and **Table 2**.
- [ ] **2.2 Train / Fine-tune `HaMeR` on DexYCB (`train.py`):**
  - Following TA guidance and available compute (full fine-tuning on HPC Cluster, or Decoder Head / LoRA fine-tuning on 8–16 GB GPU), train on the 80% train split, select best checkpoint on the 10% val split logged in **W&B**, and evaluate once on the 10% test split.
  - Populate `HaMeR` row of **Table 1**.
- [ ] **2.3 Comparative Analysis (for Report):**
  - Discuss pros/cons of `HaMeR-pretrained` (trained on 2.7M multi-dataset samples *including DexYCB*, strong articulated pose prior `PAV`/`PAJ`) vs. `HaMeR` trained on the 10% DexYCB subset (domain calibration to DexYCB's fixed camera setup vs. overfitting risk on a single subject).

---

### PHASE 3 — HOI Pose Estimation Model (`Table 2` & `Fig. 4`) *(Mandatory Part 3)*

**Minimum target metrics to beat (Baseline from Table 2):**

| Metric | MPVPE ↓ | RRV ↓ | PAV ↓ | AUCV ↑ | MPJPE ↓ | RRJ ↓ | PAJ ↓ | AUCJ ↑ | ADD ↓ | PD ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline** | `72.82` | `64.51` | `8.80` | `0.17` | `57.62` | `21.20` | `11.02` | `0.11` | `96.90` | `2.42` |
| **Our Target** | **< 55** | **< 40** | **< 8.5** | **> 0.35** | **< 45** | **< 19** | **< 10.5** | **> 0.35** | **< 70** | **< 2.0** |

**Execution steps:**
- [ ] **3.1 MVP Baseline Architecture (`models/hoi_net.py`):**
  - Frozen HaMeR `ViT-H` backbone -> spatial feature maps -> `AdaptiveAvgPool2d` + shared projection MLP (LayerNorm + GELU/Dropout).
  - **Hand Head 1 (MLP):** MANO pose/shape + global 3D translation.
  - **Hand Head 2 (MLP):** relative 3D coordinates of 21 hand joints.
  - **Object Head (MLP):** `concat(shared_feat, obj_category_embedding)` -> 3D translation + normalized unit quaternion ($q / \|q\|_2$).
  - Baseline multi-task MSE loss supervising hand mesh/translation, 3D joints, object translation & rotation, and relative hand-object translation.
- [ ] **3.2 Targeted Improvements to Beat the Baseline (Validation Ablations + W&B):**
  1. **Crop & Camera Conditioning (CLIFF-style):** concatenate normalized crop bbox `(cx, cy, scale)` and camera intrinsics to the shared feature vector -> dramatically reduces global depth/translation ambiguity (`MPVPE`, `MPJPE`, `ADD`).
  2. **Antipodal-safe Rotation Loss:** replace naive quaternion MSE with `min(||q - q*||, ||q + q*||)` or geodesic loss `1 - |<q, q*>|` (or predict continuous 6D rotation converted to unit quaternion) + differentiable transformed object point-cloud loss (direct proxy for `ADD`).
  3. **Hand-Object Consistency & Physics:** tune relative translation loss weight ($t_{\text{obj}} - t_{\text{hand}}$) and optionally add 2D reprojection consistency / mild penetration regularization to keep `PD < 2.42 mm`.
  4. **HaMeR Prior / Residual Refinement:** optionally leverage HaMeR's pretrained Transformer Decoder prior for articulated hand pose (`PAV`/`PAJ`) while new heads refine global translation and object pose.
- [ ] **3.3 Final Evaluation (`Table 2`) & Error Analysis:**
  - Compare `HaMeR-pretrained`, `Baseline`, and `Your model` across all 10 metrics.
  - Break down error sources: hand vs. object, global translation vs. articulated pose (`MPJPE` vs `RRJ` vs `PAJ`), rotation vs. translation on `ADD`, per-YCB-object performance.
- [ ] **3.4 Qualitative Results (`Fig. 4`):**
  - Render predicted MANO hand mesh (778 vertices) + transformed YCB object mesh overlaid on RGB with transparency (`alpha = 0.65`) and distinct colors + 2D projected joints, showing **Original RGB | Ground Truth | Prediction** (including both successes and failure cases: severe occlusions, depth errors, interpenetrations).

---

### PHASE 4 — Advanced Extension: Contact Pose Estimation (`ContactNet`)

**Why this extension:**
- Simplest and fastest to implement and train on any GPU (frozen HOI backbone & pose heads; trains only a small MLP head).
- Directly reuses the 3D hand-object mesh distance pipeline already implemented in Phase 1.

**Execution steps:**
- [ ] **4.1 Ground-Truth Contact Maps:** for every active-contact frame, label each of the 778 MANO vertices as `1` if its Euclidean point-to-surface distance to the transformed YCB mesh is $\le 5$ mm, else `0`. Document all parameters (distance threshold, mesh sampling, average positive vertex ratio ~5–15% -> severe class imbalance).
- [ ] **4.2 `ContactNet` Architecture (`models/contact_net.py`):**
  - Freeze the trained HOI backbone and pose heads from Phase 3.
  - Attach a lightweight MLP contact head consuming shared latent features -> 778 per-vertex contact logits (optionally concatenating `obj_category_embedding` and predicted relative pose to boost F1/IoU).
- [ ] **4.3 Training & Class Imbalance Handling (Ref. [8]):**
  - Train baseline with `BCEWithLogitsLoss()`.
  - Compare against imbalance-aware objectives inspired by Ref. [8] (`BCEWithLogitsLoss(pos_weight=...)`, `Focal Loss + Dice Loss`) and tune the classification threshold $\tau$ on Validation to maximize `F1-Score` and `IoU`.
- [ ] **4.4 Results (`Table 3`), Diagram & Visualizations (`Fig. 5`):**
  - Populate **Table 3** (`Precision`, `Recall`, `F1-Score`, `IoU`).
  - Provide a clear architecture diagram (`Frozen ViT-H -> Shared Features -> Frozen Pose Heads + Trainable Contact MLP -> 778 Contact Probs`).
  - Render 3D visualizations (Fig. 5 style) highlighting predicted vs. GT contact vertices on the hand mesh next to the object mesh.

---

### PHASE 5 — Reproducibility, Code Cleanup & Final Report

- [ ] **5.1 End-to-End Reproducibility Check:** verify on a clean environment that `requirements.txt`, `scripts/prepare_splits.py`, `train.py`, and `eval.py` cleanly reproduce all tables and figures.
- [ ] **5.2 Final Report (English, LaTeX recommended):**
  1. *Introduction & Literature Review* (HOI Pose vs. Reconstruction taxonomy, parametric vs. non-parametric/implicit hand representations, metrics, losses).
  2. *Dataset & Preprocessing* (DexYCB 10%, Active Object 2–5 mm, 80/10/10 video split, data augmentation, Fig. 2).
  3. *HaMeR Benchmark on DexYCB* (Setup, Table 1, pretrained vs. DexYCB-trained discussion).
  4. *HOI Pose Estimation Model* (Architecture diagram, multi-task loss, ablations, Table 2 vs. Baseline, error analysis, qualitative overlays Fig. 4).
  5. *Extension: Contact Pose Estimation* (Contact map parameters, `ContactNet` diagram, class-imbalance ablation, Table 3, visualizations Fig. 5).
  6. *Conclusions & Limitations*.

---

## 5. Suggested Role Split (4-Person Team)

| Role | Owner | Core Responsibilities | Key Deliverables |
| :--- | :--- | :--- | :--- |
| **1. Data & Geometry Lead** | Member 1 | DexYCB setup, `calibration`/`models`/`MANO`, `DexYCBHOIDataset`, Active Object & Contact GT, 80/10/10 split, 3D rendering | `data/`, `utils/mano_utils.py`, `utils/visualization.py`, `configs/splits/`, Fig. 2 & Fig. 4 |
| **2. HaMeR & Metrics Lead** | Member 2 | `HaMeR` integration, `HaMeR-pretrained` eval, `HaMeR` training (Part 2), all 10 metrics + unit tests | `models/hamer_wrapper.py`, `utils/metrics.py`, `utils/geometry.py`, `eval.py`, Table 1 |
| **3. HOI Modeling Lead** | Member 3 | `HOINet` architecture, multi-task losses, bbox/camera conditioning, training loop + W&B, ablations to beat Baseline | `models/hoi_net.py`, `models/losses.py`, `train.py`, Table 2 & Error Analysis |
| **4. Extension & Report Lead** | Member 4 | Literature review, `ContactNet` (Part 4, class imbalance, threshold tuning), architecture diagrams, LaTeX report coordination | `models/contact_net.py`, Table 3, Fig. 5, Literature Review & Final Report |

### Team Git & Experiment Rules (Lab 3)
1. **Branching:** Keep `main` / `dev` clean; work on feature branches (`feat/data-pipeline`, `feat/hamer-eval`, `feat/hoi-model`, `feat/contact-net`) and merge via Pull Requests.
2. **Small, clear commits:** e.g., `feat(metrics): add PA-MPJPE and ADD unit tests`.
3. **Never commit large files:** always run `git status` before pushing to verify no `.tar.gz`, `.pth`, images, or `dataset/` files are staged.
4. **Track all runs in W&B:** log full config, git commit hash, train/val loss curves, and validation metrics per epoch.

---

## 6. Immediate Next Steps (Finishing Phase 0)

1. Ask the TA about PoliTO HPC Cluster access and clarify the remaining open questions in `Docs/TA_QUESTIONS.md`.
2. Create the Python 3.10 + CUDA PyTorch virtual environment on the chosen compute environment (Cluster, Local PC, or Colab) and run `python scripts/check_env.py`.
3. Download `calibration/` and `models/` from DexYCB, register on `mano.is.tue.mpg.de` for `MANO_RIGHT.pkl` / `MANO_LEFT.pkl`, and download the pretrained HaMeR checkpoint.
4. Create the shared W&B project (`hoi-aml-2026`) and start **Phase 1**!
