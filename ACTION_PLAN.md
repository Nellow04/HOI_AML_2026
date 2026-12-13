# Action Plan — HOI_AML_2026 Project

> **Title:** *Estimating Poses of Hands Interacting with Objects Using Transformers*  
> **Course:** Advanced Machine Learning (A.Y. 2026/27 — Politecnico di Torino, VANDAL Lab)  
> **TA:** Stephany Ortuño (Weekly online meeting: Wednesdays 17:00–18:00 — `https://meet.google.com/haq-dbod-cpp`)  
> **Reference Paper:** HaMeR — *Reconstructing Hands in 3D with Transformers* (Pavlakos et al., CVPR 2024)  
> **Team:** 4 members — **Nello**, **Riccardo**, **Alessio**, **Francesco**  
> **Compute Strategy (Colab-First):** All experiments run on **Google Colab GPU** (`--profile colab_t4` default, T4 16 GB VRAM, or `colab_pro` for L4/A100), following Lab 3's GitHub + Colab + Google Drive + Weights & Biases workflow. Local execution (`--profile local_3070` / `cpu_debug`) remains supported without code changes.

---

## 0. Locked-In Decisions & Course Constraints (Specs, Q&A, Labs)

All team members are aligned on these finalized project decisions (grounded in `Docs/Labs` and `Docs/Q&A.txt`):

1. **Course Lab Methodology (`Docs/Labs`):**
   - **Labs 1 & 2:** Custom `torch.utils.data.Dataset` (`__init__`, `__len__`, `__getitem__`), `DataLoader`, separate `torchvision.transforms` for `train` vs `val`/`test`, modular `nn.Module` classes, explicit `train_loop` / `val_loop`, saving weights with `torch.save(model.state_dict(), ...)`.
   - **Lab 3 (Official Project Skeleton & Colab Workflow):** Develop modular Python code locally, push to GitHub, clone onto **Google Colab**, load data onto fast local Colab SSD, log all experiments to **Weights & Biases (`wandb`)**. **STRICT RULE: never push datasets or checkpoints to GitHub!**
   - **Lab 4 (Experimental Hygiene):** Tune all hyperparameters (`lr`, `batch_size`, `weight_decay`, architecture, loss weights) **strictly on Train + Validation**; evaluate on the **Test Set only once at the end** for the final report tables.
   - **Labs 5 & 6 (Transfer Learning & ViT):** Reuse a pretrained Vision Transformer backbone frozen (`requires_grad = False`) with task-specific prediction heads.
2. **Confirmed TA Rulings (`Docs/Q&A.txt`):**
   - **Compute:** No PoliTO server access for the course; TA recommends **Google Colab**.
   - **Active Object:** 3D **mesh-to-mesh distance** between hand and object with a **2–5 mm** threshold (we use **5.0 mm**).
   - **80 / 10 / 10 Split (Anti-Leakage with HaMeR):** `20200709-subject-01` contains **100 scenes** (20 YCB objects × 5 trials × 8 cameras). Pretrained HaMeR was trained on DexYCB's official `s0` train split (4 trials per object = 80 scenes), leaving **1 trial per object (20 scenes) unseen**. Confirmed by the TA: split **by scene**, put the **80 `s0`-seen scenes in Train (80%)**, and split the **20 `s0`-unseen scenes into 10 Validation (10%) + 10 Test (10%)** (balanced across object geometry/difficulty and left/right hands). Zero video leakage AND zero pretrained-HaMeR leakage into Val/Test!
   - **Off-Screen Hand Filter:** Filter out frames where the hand projects completely outside `[0, 640) × [0, 480)` by requiring **at least 1 2D joint inside the frame** (confirmed by TA).
   - **Extended Data Augmentation (Train only):** Because active-contact + visibility filtering reduces the number of valid frames, apply **pose-safe extended augmentations** beyond `ColorJitter` and `GaussianBlur`: `GaussianNoise`, `RandomAdjustSharpness`, `RandomGrayscale`, `RandomErasing` (occlusion simulation), and `RandomCropBBoxJitter` (updating crop bbox metadata without altering camera-space 3D GT).
   - **Camera Calibration:** Use `calibration/` from the original DexYCB release (`https://dex-ycb.github.io/`).
3. **Selected Extension (Fastest, Cleanest & Colab-Friendly):**
   - **Contact Pose Estimation (`ContactNet`)** — Ref. [8]: keeps the HOI model from Part 3 completely frozen and trains a lightweight MLP head predicting contact probability over the 778 MANO vertices, directly reusing the **same 3D mesh-to-mesh distance pipeline ($\le 5$ mm)** built in Phase 1.

---

## 1. Repository Structure (Aligned with Lab 3)

```text
HOI_AML_2026/
├── ACTION_PLAN.md              # This finalized roadmap
├── README.md                   # Colab-first setup, Drive layout, and reproduction commands
├── requirements.txt            # Portable Python dependencies
├── .gitignore                  # Excludes dataset/, Docs/dataset/, *.tar.gz, checkpoints/, wandb/, venv
│
├── Docs/                       # Course materials (Docs/dataset/ is gitignored!)
│   ├── Labs/
│   ├── Reference papers/
│   ├── Q&A.txt                 # Updated TA Q&A log
│   ├── TA_QUESTIONS.md         # Remaining open questions for TA Stephany Ortuño
│   └── dataset/                # [GITIGNORED] Raw archive 20200709-subject-01.tar.gz
│
├── configs/                    # YAML configs + committed deterministic splits
│   ├── base.yaml               # Default profile: colab_t4 + extended augmentations + paths
│   ├── splits/                 # train_seqs.json, val_seqs.json, test_seqs.json (COMMITTED!)
│   ├── hamer_eval.yaml
│   ├── hoi_baseline.yaml
│   ├── hoi_improved.yaml
│   └── contact_net.yaml
│
├── dataset/                    # [GITIGNORED] Local/Colab extracted data & external 3D assets
│   ├── dexycb/
│   │   ├── 20200709-subject-01/    # Extracted subject-01 (~12 GB) or compact crops archive on Colab
│   │   ├── calibration/            # From original DexYCB (intrinsics, extrinsics, MANO betas)
│   │   └── models/                 # From original DexYCB (20 YCB 3D .obj meshes)
│   ├── mano/                       # MANO_RIGHT.pkl, MANO_LEFT.pkl (from mano.is.tue.mpg.de)
│   └── cache/                      # Filtered index parquet, contact maps, optional cached ViT features
│
├── checkpoints/                # [GITIGNORED] Pretrained HaMeR & trained checkpoints (.pth)
│
├── data/                       # PyTorch Dataset, DataLoader, transforms & preprocessing
│   ├── __init__.py
│   ├── dexycb_dataset.py       # DexYCBHOIDataset (RGB crop, MANO, 6D obj, bbox metadata, intrinsics)
│   ├── transforms.py           # Hand crop, left->right flip, extended pose-safe augmentations
│   └── active_object.py        # 3D mesh-to-mesh distance (<= 5 mm), visibility filter & contact maps
│
├── models/                     # PyTorch architectures (nn.Module)
│   ├── __init__.py
│   ├── hamer_wrapper.py        # Interface to HaMeR (ViT-H backbone + Transformer Decoder + MANO)
│   ├── hoi_net.py              # Part 3: Frozen ViT-H + pooling/proj + 2 Hand Heads + Object Head
│   ├── contact_net.py          # Part 4: Frozen HOI + MLP Contact Head (778 logits)
│   └── losses.py               # Multi-task HOI loss + antipodal-safe quat loss + BCE/Focal/Dice
│
├── utils/                      # Shared utilities
│   ├── __init__.py
│   ├── config.py               # YAML loader + hardware profiles + env-var path expansion
│   ├── seed.py                 # Seeding, device/AMP (fp16/bf16), W&B helper
│   ├── metrics.py              # All 10 metrics (MPVPE..AUCJ, ADD, PD) + Precision/Recall/F1/IoU
│   ├── geometry.py             # Quaternions, rotations, 3D->2D projection, Procrustes alignment
│   ├── mano_utils.py           # DexYCB 51D PCA pose_m <-> 3D MANO vertices/joints conversion
│   └── visualization.py        # Fig. 2 inspection, Fig. 4 transparent overlays (alpha=0.65), Fig. 5 contacts
│
├── scripts/                    # Standalone preprocessing & verification scripts
│   ├── check_env.py            # Phase 0 sanity check (Python, CUDA, packages, assets)
│   ├── prepare_splits.py       # Generates s0-unseen 80/10/10 split + valid-frame index + contact maps
│   ├── pack_colab_crops.py     # Builds compact ~1-2 GB hand-crop archive for ultra-fast Colab staging
│   ├── inspect_dataset.py      # Generates Fig. 2 plots & dataset/visibility statistics
│   └── cache_vit_features.py   # [Optional] Pre-extracts ViT-H features for 2-min head/loss ablations
│
├── notebooks/                  # Google Colab runner & visual inspection notebooks
│   ├── colab_runner.ipynb      # Mount Drive -> clone/pull repo -> unpack to /content -> train/eval
│   └── 01_data_inspection.ipynb
│
├── train.py                    # Unified training entrypoint (--profile colab_t4, --resume, W&B)
└── eval.py                     # Unified evaluation entrypoint + table export (Tables 1, 2, 3)
```

---

## 2. Verified Dataset Schema (`20200709-subject-01.tar.gz`)

The archive (`11.56 GB`) is **Subject 01** from DexYCB (10% of the full dataset):
- **100 video scenes** = **20 YCB objects × 5 trials per object**, each recorded by **8 synchronized cameras** (`836212060125`, `839512060362`, `840412060917`, `841412060263`, `932122060857`, `932122060861`, `932122061900`, `932122062010`).
- `meta.yml`: `serials`, `num_frames`, `extrinsics`, `ycb_ids`, `ycb_grasp_ind`, `mano_sides` (`right`/`left`), `mano_calib` (links to Subject 01 $\beta$ in `calibration/`).
- Per-frame files (`XXXXXX`):
  - `color_XXXXXX.jpg`: RGB (`480×640`).
  - `aligned_depth_to_color_XXXXXX.png`: 16-bit depth in mm (`480×640`).
  - `labels_XXXXXX.npz`:
    - `seg` `(480, 640) uint8`: `0` = bg, `1..21` = YCB object IDs, `255` = hand.
    - `pose_y` `(N_obj, 3, 4) float32`: 6D object poses `[R | t]` in camera space (**meters**).
    - `pose_m` `(1, 51) float32`: MANO PCA pose (`3` global orient + `45` PCA components with `use_pca=True, flat_hand_mean=False` + `3` global translation in **meters**).
    - `joint_3d` `(1, 21, 3) float32`: 21 3D hand joints in **meters** (`-1` if absent).
    - `joint_2d` `(1, 21, 2) float32`: 21 2D hand joints in pixels (can fall outside `[0, 640) × [0, 480)`!).

> **Unit reminder:** DexYCB stores 3D positions in **meters**, while all evaluation metrics (`MPVPE`, `MPJPE`, `ADD`, `PD`, `5 mm` contact threshold, `AUC 0–50 mm`) are in **millimeters (`× 1000`)**.

---

## 3. Google Colab Engineering Architecture (Fast, Safe & Team-Shared)

Running everything smoothly on Google Colab across 4 teammates requires 4 engineering rules baked into our workflow:

1. **Shared Google Drive Folder (Persistent Storage Only — Never Train Directly Off Drive!):**
   Create one shared folder `MyDrive/HOI_AML_2026/` containing:
   - `raw/` -> `20200709-subject-01.tar.gz`, `calibration.tar.gz`, `models.tar.gz`, `MANO_RIGHT.pkl`, `MANO_LEFT.pkl`, `hamer_ckpt/`
   - `preprocessed/` -> **`dexycb_s01_valid_crops.tar`** (~1–2 GB compact archive built once in Phase 1!) + `valid_frames.parquet` + `contact_maps.npz`
   - `checkpoints/` -> persistent `.pth` checkpoints saved every epoch (`OUTPUT_DIR=/content/drive/MyDrive/HOI_AML_2026/checkpoints`)
2. **Fast Local SSD Staging (`/content/data/`):**
   Reading 50,000 tiny `.jpg` files directly over Google Drive FUSE is 20–50× slower and triggers Drive rate limits. Instead, `notebooks/colab_runner.ipynb` copies the compact archive from Drive to Colab's local NVMe SSD (`/content/data/`) and extracts it in **~30–60 seconds** at session startup.
3. **Disconnect-Proof Training (`--resume` + `wandb`):**
   - `train.py` saves `last.pth` (model + optimizer + AMP scaler + scheduler + epoch) and `best.pth` directly to Google Drive after every epoch.
   - If Colab disconnects, re-running with `--resume <drive>/last.pth` picks up seamlessly from the last completed epoch.
   - All metrics, curves, and qualitative overlays are logged live to **Weights & Biases (`hoi-aml-2026`)** so all 4 members can track runs asynchronously.
4. **Hardware Profiles (`configs/base.yaml`):**
   - `colab_t4` *(default)*: T4 / P100 16 GB VRAM, `batch_size=32`, `fp16`, `num_workers=2`.
   - `colab_pro`: L4 (24 GB) / A100 (40–80 GB), `batch_size=64`, `bf16`, `num_workers=4`.
   - `local_3070` / `cpu_debug`: Optional local development & smoke testing.
   - **Bonus for Part 2B (`HaMeR` training on T4 16 GB):** use `fp16` + `gradient_checkpointing` + `grad_accum` (or Transformer Decoder Head / LoRA fine-tuning, depending on TA confirmation) to stay comfortably within 16 GB VRAM.

---

## 4. Phase-by-Phase Roadmap (Phases 0 → 5)

### PHASE 0 — Repo Setup, Shared Drive & Colab Runner *(COMPLETE — Ready for Wave 2!)*

- [x] **0.1 `.gitignore` created** (`Docs/dataset/`, `dataset/`, `checkpoints/`, `*.tar.gz`, `*.pth`, API keys safely excluded).
- [x] **0.2 Lab 3 repository skeleton & Colab-first configs created** (`configs/base.yaml`, `utils/config.py`, `utils/seed.py`, `scripts/check_env.py`, `train.py`, `eval.py`, `requirements.txt`, `README.md`).
- [x] **0.3 Shared Google Drive folder (`HOI_AML_2026/`) created & populated** (`20200709-subject-01.tar.gz`, `calibration.tar.gz`, `models.tar.gz`, `MANO_RIGHT.pkl`, `MANO_LEFT.pkl`, and pretrained `hamer_ckpt/` + `hamer_ft_best.pth`).
- [x] **0.4 `notebooks/colab_runner.ipynb` created & verified on Colab T4** (now defaults to `USE_COMPACT_CROPS = True` for ~20s session startup!).
- [x] **0.5 Shared Weights & Biases project (`hoi-aml-2026`) created.**
- [ ] **0.6 Bring remaining open questions (`Docs/TA_QUESTIONS.md`)** to Wednesday's TA meeting / Discord.

---

### PHASE 1 — Data Inspection, Active Object, Anti-Leakage Split & Metrics *(COMPLETE — GATE 1 OPEN!)*

- [x] **1.1 GT MANO Verification (`utils/mano_utils.py`):** chumpy-free Python 3.13 loader + explicit 45-PCA expansion verified against DexYCB `joint_3d`: **right hand = `0.000 mm` mean/max error**, **left hand = `0.235 mm` mean (`0.000 mm` wrist)**.
- [x] **1.2 Valid-Frame Filtering (`data/active_object.py`):** executed across all 100 scenes × 8 cameras (3 min 50 s on Colab T4 via dense `cKDTree`):
  - **Total frames scanned:** `58,160`
  - **Hand present (`joint_3d != -1`):** `55,424` (`95.3%`)
  - **In-frame visible (`>= 1` joint in `640×480`):** `53,849` (`92.6%`)
  - **Active contact (`<= 5.0 mm`):** **`37,781`** (`65.0%`) — `valid_frames.parquet` & `contact_maps.npz` saved to shared Drive!
  - **Mean contact vertex ratio (for Part 4 `ContactNet`):** **`10.55%`** (~1:8.5 class imbalance).
- [x] **1.3 HaMeR-Unseen 80 / 10 / 10 Split (`configs/splits/*.json` committed):**
  - **Train:** `80` `s0`-seen scenes (`40R / 40L`, all `20` YCB objects, trials `0..3`) → **`30,479` valid frames (`80.7%`)**
  - **Val:** `10` `s0`-unseen scenes (`5R / 5L`, `2` symmetric objects, trial `4`) → **`3,750` valid frames (`9.9%`)**
  - **Test:** `10` `s0`-unseen scenes (`5R / 5L`, `2` symmetric objects, trial `4`) → **`3,552` valid frames (`9.4%`)**
- [x] **1.4 Compact Colab Packager (`scripts/pack_colab_crops.py`):** built **`dexycb_s01_valid_crops.tar` (`1.18 GB`, 37,781 frames)** on shared Google Drive (12× smaller than raw DexYCB!).
- [x] **1.5 `DexYCBHOIDataset` & Extended Pose-Safe Augmentations (`data/dexycb_dataset.py`, `data/transforms.py`):** implemented & ready for Wave 2.
- [x] **1.6 Inspection Plots (`scripts/inspect_dataset.py`):** **Figure 2** samples + distribution charts saved in `MyDrive/HOI_AML_2026/figures/phase1/`.
- [x] **1.7 Unit-Tested Metrics Suite (`utils/metrics.py`, `tests/test_phase1.py`):** 9/9 unit tests passing.

---

### PHASE 2 — HaMeR Benchmark on DexYCB (`Table 1`) *(Wave 2 Validation COMPLETE — Test Set Held for Wave 3!)*

**Validation Results (`3,750` `s0`-unseen frames, `5R / 5L`, Colab T4 `fp16`):**

| Model (Val `s0`-unseen) | MPVPE [mm] ↓ | RRV [mm] ↓ | PAV [mm] ↓ | AUCV (0–50 mm) ↑ | MPJPE [mm] ↓ | RRJ [mm] ↓ | PAJ [mm] ↓ | AUCJ (0–50 mm) ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **HaMeR-pretrained** | `45.28` | **`7.60`** | **`3.97`** | `0.34` | `45.32` | **`7.91`** | **`4.17`** | `0.34` |
| **HaMeR (FT, ep 5)** | **`24.74`** | `9.79` | `4.27` | **`0.60`** | **`24.86`** | `10.14` | `4.48` | **`0.59`** |

- [x] **2.1 `HaMeR-pretrained` Evaluation (`models/hamer_wrapper.py`, `eval.py`, `configs/hamer_eval.yaml`):** standalone chumpy/yacs-free ViT-H + Transformer Decoder + MANO wrapper (26/26 unit tests passing) evaluated on all `3,750` unseen Val frames (`AUCV_PA = 0.9205`, `AUCJ_PA = 0.9166`), verifying exact calibrated crop→full-image mapping and left-hand 3D un-flip (`16` GT-vs-Pred qualitative panels saved).
- [x] **2.2 `HaMeR` Fine-Tuned on DexYCB (`models/hamer_trainer.py`, `train.py --task hamer` on Colab T4 16 GB):** fine-tuned last 4 ViT-H blocks + full Transformer Decoder (`118.21M / 670.41M` params, `fp16` AMP + gradient checkpointing, `grad_accum=2`, 5 epochs, W&B run `p2_hamer_partial_vit4_ep5`). Saved best checkpoint to `MyDrive/HOI_AML_2026/checkpoints/hamer_ft_best.pth`: cuts global error by **-45.4% MPVPE (`45.28 → 24.74 mm`) / -45.1% MPJPE (`45.32 → 24.86 mm`)** and boosts **AUCV (`0.34 → 0.60`) / AUCJ (`0.34 → 0.59`)**.
- [ ] **2.3 Single Final Test Evaluation & Critical Discussion (Wave 3):** run `--split test` **once** for both rows of **Table 1** (and Row 1 of **Table 2**) and write Report Section 3 analyzing the domain-adaptation vs. multi-dataset-prior trade-off (`MPVPE`/`MPJPE`/`AUC` gains vs. slight `RRV`/`PAV` specialization on Subject-01).

---

### PHASE 3 — HOI Pose Estimation Model (`Table 2` & `Fig. 4`) *(Code Merged on `dev` — Colab Training IN PROGRESS!)*

**Minimum target metrics to beat (Baseline from Table 2):**

| Metric | MPVPE ↓ | RRV ↓ | PAV ↓ | AUCV ↑ | MPJPE ↓ | RRJ ↓ | PAJ ↓ | AUCJ ↑ | ADD ↓ | PD ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline** | `72.82` | `64.51` | `8.80` | `0.17` | `57.62` | `21.20` | `11.02` | `0.11` | `96.90` | `2.42` |
| **Our Target** | **< 55** | **< 40** | **< 8.5** | **> 0.35** | **< 45** | **< 19** | **< 10.5** | **> 0.35** | **< 70** | **< 2.0** |

- [x] **3.1 MVP Baseline & Improved Codebase (`models/hoi_net.py`, `models/mano_diff.py`, `models/losses.py`, `models/hoi_trainer.py`, `configs/hoi_{baseline,improved}.yaml`, `train.py --task hoi`, `tests/test_part3_hoi.py`):** merged onto `dev` (PR #9) — frozen HaMeR `ViT-H` backbone -> spatial feature pooling + shared projection MLP (`LATENT_DIM = 512`), Hand Head 1 (MANO 48D pose + global 3D translation), Hand Head 2 (21 wrist-relative 3D joints), Object Head (`obj_category_embedding[21]` -> 3D translation + unit quaternion / 6D rotation), differentiable `DifferentiableDexYCBMano`, multi-task MSE & improved losses, lightweight (~50 MB) atomic checkpoints + `--resume`, and verified end-to-end against both `eval.py` and `ContactNet`.
- [ ] **3.2 Colab Training & Targeted Improvements to Beat Baseline (IN PROGRESS — tracked in W&B `p3_hoi_*` on Val):**
  1. Train **MVP Baseline** (`configs/hoi_baseline.yaml` → `hoi_mvp.pth` on Drive) to immediately unblock `ContactNet` ablations & qualitative diagnostics.
  2. Train **Improved Model** (`configs/hoi_improved.yaml` → `hoi_best.pth`, **opens Gate 2**): CLIFF-style `crop_meta` pinhole back-projection, `hand_residual` object translation, continuous 6D rotation + antipodal-safe loss, differentiable 256-point YCB `ADD` loss, 2D reprojection consistency, and L1 penetration regularization (`w_penetration=25.0`).
  3. *(Optional speedup)* Fast `CachedFeatureDataset` (`_getitem_fast_dexycb`, zero JPEG I/O) ready whenever `--cached-features-dir` is used for rapid head/loss ablations before the final augmented end-to-end run.
- [ ] **3.3 Final Evaluation (`Table 2`) & Error Analysis (Wave 3):** run `--split test` **once**, compare `HaMeR-pretrained`, `Baseline`, and `Your model`; dissect hand vs. object error, global translation vs. articulated pose, rotation vs. translation on `ADD`, and per-object breakdown.
- [ ] **3.4 Qualitative Overlays (`Fig. 4`):** render predicted MANO hand mesh (778 vertices) + transformed YCB mesh over RGB with transparency (`alpha = 0.65`) and distinct colors + projected 2D joints, side-by-side with GT (`scripts/render_qualitative.py --mode compare`: successes + failure cases).

---

### PHASE 4 — Advanced Extension: Contact Pose Estimation (`ContactNet`) *(Code, TikZ & Lit. Review Merged on `dev` — Ready for `hoi_mvp.pth`!)*

- [x] **4.1 Ground-Truth Contact Maps:** 778-vertex binary contact maps ($\le 5.0$ mm distance via 4,096-point canonical YCB surface `cKDTree`) cached in `contact_maps.npz` (`10.55%` mean positive-vertex ratio across `37,781` valid frames).
- [x] **4.2 `ContactNet`, Losses, Trainer & Fig. 5 Renderer (`models/contact_net.py`, `models/contact_trainer.py`, `configs/contact_net.yaml`, `scripts/visualize_contacts.py`, `tests/test_part4_contact.py`):** merged onto `dev` (PRs #6 & #8) — wraps frozen `HOINet` (auto-rebuilt from `ckpt["model_cfg"]`, `attach_mano=False`, `canonical_right_hand: false`), supports optional object embedding & predicted relative pose ablations, `BCE` / `Weighted BCE` (scalar & per-vertex) / `Focal + Dice` losses, Val-only $\tau \in [0.10, 0.90]$ sweep, feature caching, headless colorblind-safe Okabe–Ito Fig. 5 renderer, and verified live against Track 3's `HOINet`.
- [ ] **4.3 Training & Class Imbalance Ablation (Wave 2 on Val, Ref. [8]):** run `python -m models.contact_trainer` on `hoi_mvp.pth` comparing `bce` vs. `weighted_bce` (scalar & per-vertex) vs. `focal_dice` + feature ablations and tune $\tau^\star$ on Val (`table3b_contact_ablation.tex`); then retrain winning config on final `hoi_best.pth` after Gate 2 (~10 min on Colab T4).
- [ ] **4.4 Final Results (`Table 3`) & Visualizations (`Fig. 5`) (Wave 3):** run single `--split test` evaluation at $\tau^\star$ (`Precision`, `Recall`, `F1-Score`, `IoU`) and export final Fig. 5 3D contact heatmaps (TikZ architecture diagrams `report/diagrams/{hoinet,contactnet}.tex` already merged!).

---

### PHASE 5 — Reproducibility, Code Cleanup & Final Report

- [ ] **5.1 End-to-End Colab Reproducibility Check (Wave 3):** verify from a fresh Colab runtime that `notebooks/colab_runner.ipynb` + `pytest tests/` + `train.py` (smoke test) + `eval.py --split test` reproduce every table and figure cleanly.
- [ ] **5.2 Final Report (English, modular Overleaf LaTeX in `report/`):**
  - [x] Shared LaTeX template (`report/main.tex`, `report/references.bib` with 36 citations, `report/diagrams/{hoinet,contactnet}.tex`).
  - [x] Section 1: *Introduction & Literature Review* (`report/sections/01_introduction.tex` — drafted by Francesco).
  - [x] Section 2: *Dataset & Preprocessing* (`report/sections/02_dataset.tex` — completed by Nello; pending PNG copy from Drive into `report/figures/`).
  - [ ] Section 3: *HaMeR Benchmark on DexYCB* (`report/sections/03_hamer_benchmark.tex` — Table 1 & critical analysis by Riccardo).
  - [ ] Section 4: *HOI Pose Estimation Model* (`report/sections/04_hoi_model.tex` — ablations, Table 2 vs. Baseline, error analysis & Fig. 4 by Alessio + Nello).
  - [ ] Section 5: *Extension: Contact Pose Estimation* (`report/sections/05_contact_extension.tex` — method & TikZ drafted by Francesco; pending Wave 2/3 ablation, Table 3 & Fig. 5).
  - [ ] Section 6: *Conclusions & Limitations* + Abstract headline numbers + author surnames (`report/main.tex`).

---

## 5. Parallel Execution Plan (4-Person Team: Nello, Riccardo, Alessio, Francesco)

We work **in parallel across 4 dedicated tracks** so nobody sits idle waiting for another phase to finish. Thanks to our **Colab-first** architecture, all 4 members have independent Google Colab GPU runtimes (**up to 4 T4 GPUs running simultaneously**) connected to the same shared Google Drive folder and the same **Weights & Biases** project (`hoi-aml-2026`).

*(Track assignments below can be freely swapped among teammates before Wave 1 begins.)*

### 5.1 Synchronization Gates & Shared Interface Contracts

Only **two lightweight sync gates** exist across the entire project — and neither blocks writing or unit-testing code:

- **Gate 1 — Preprocessed Dataset & Splits Ready *(OPEN — COMPLETED BY NELLO!)*:**  
  `configs/splits/*.json` committed to Git + `valid_frames.parquet`, `contact_maps.npz`, and `dexycb_s01_valid_crops.tar` (`1.18 GB`, `37,781` valid active-contact frames) ready on shared Google Drive (`MyDrive/HOI_AML_2026/preprocessed/`), with MANO GT verified (`0.000 mm` right / `0.235 mm` left).  
  *Real GPU training & evaluation for Parts 2, 3, and 4 are now UNLOCKED!*
- **Gate 2 — Final `HOINet` Checkpoint (`hoi_best.pth`) Ready (End of Wave 2):**  
  Best Part 3 model beating the Baseline on Validation saved to shared Google Drive.  
  *Unlocks the final 10-minute training run of `ContactNet` for official Table 3 numbers (all `ContactNet` code and ablations are already built and tested earlier on the MVP HOI checkpoint!).*

**Locked Interface Contracts (so Tracks 1–4 develop independently with zero merge friction):**
1. **Dataset Batch Contract (already implemented in `data/dexycb_dataset.py`):**  
   Every batch dictionary exposes: `image (B,3,256,256)`, `crop_meta (B,7)`, `intrinsics (B,3,3)`, `hand_joints_3d (B,21,3)`, `hand_joints_3d_rel (B,21,3)`, `mano_pose (B,48)`, `mano_trans (B,3)`, `mano_betas (B,10)`, `is_left_hand (B,)`, `obj_id (B,)`, `obj_class_idx (B,)`, `obj_rotmat (B,3,3)`, `obj_quat (B,4)`, `obj_trans (B,3)`, `rel_trans (B,3)`, and `contact_mask (B,778)`.
2. **HaMeR Backbone Contract (`models/hamer_wrapper.py`):**  
   Exposes `extract_vit_features(image) -> (B, C, H', W')` (frozen ViT-H spatial feature map for `HOINet`) and `predict_hand(image, crop_meta, intrinsics, is_left_hand)` (full-image camera-space hand vertices & joints for Part 2).
3. **HOI Shared Latent Contract (`models/hoi_net.py`):**  
   Exposes `LATENT_DIM = 512`, `extract_shared_features(image, crop_meta) -> (B, 512)`, and `forward(image, crop_meta, obj_class_idx) -> dict` with keys `mano_pose`, `mano_trans`, `hand_joints_3d_rel`, `obj_trans`, `obj_quat`, `shared_feat`.
4. **ContactNet Contract (`models/contact_net.py`):**  
   Wraps a frozen `HOINet`, calls `extract_shared_features(...)` (optionally concatenating `obj_class_idx` embedding / predicted relative pose), and outputs `contact_logits (B, 778)`.
5. **Metrics Contract (already implemented in `utils/metrics.py`):**  
   All evaluations use `HOIMetricAccumulator` and `compute_contact_metrics`.

---

### 5.2 Parallel Timeline (3 Waves)

| Wave | Nello (Data, Colab Ops & Viz) | Riccardo (HaMeR & Evaluation) | Alessio (HOI Model & Losses) | Francesco (ContactNet & Report) |
| :--- | :--- | :--- | :--- | :--- |
| **Wave 1**<br>*(Start NOW → Gate 1)* | Upload raw assets to shared Drive, run Phase 1 on Colab, verify MANO `< 1 mm`, commit `configs/splits/*.json`, build `dexycb_s01_valid_crops.tar` & **Fig. 2**. *(Opens Gate 1)* | Build `models/hamer_wrapper.py` (ViT-H feature extractor + crop→full-image camera mapping + left-hand un-flip) and wire `eval.py` to `HOIMetricAccumulator` (unit-test on dummy tensors). | Build `models/hoi_net.py`, `models/losses.py` (multi-task MSE, antipodal-safe quat / 6D rot, relative trans, object point loss) and `--resume` + W&B loop in `train.py` (unit-test on dummy tensors). | Set up LaTeX report template, write **Literature Review** (Part 0), and build `models/contact_net.py` + imbalance losses (`BCE`, `pos_weight`, `Focal+Dice`) + **Fig. 5** plotting code (test on dummy tensors). |
| **Wave 2**<br>*(Gate 1 → Gate 2)*<br>**4 Colab GPUs in parallel** | Build **Fig. 4** qualitative rendering script (transparent meshes `alpha=0.65`, GT vs Pred), diagnose early HOI MVP failure cases, and optionally build `scripts/cache_vit_features.py` for fast ablations. | Run `HaMeR-pretrained` eval (**Table 1 Row 1** & **Table 2 Row 1** on Val first), train/fine-tune `HaMeR` on DexYCB (**Table 1 Row 2**), and draft Part 2 comparative analysis. | Train **HOI MVP baseline** first (immediately unblocks Francesco's ablations!), then run Val ablations (`crop_meta` conditioning, rotation/ADD loss, loss weights) until beating Baseline → `hoi_best.pth`. *(Opens Gate 2)* | Attach `ContactNet` to Alessio's **MVP HOI checkpoint**, run class-imbalance ablations (`BCE` vs `pos_weight` vs `Focal+Dice`) and tune probability threshold $\tau$ on Val; draft Part 4 architecture diagram. |
| **Wave 3**<br>*(Gate 2 → Submission)* | Generate final **Fig. 4** overlays (successes + failure cases) using `hoi_best.pth` and run a clean end-to-end Colab reproducibility audit. | Run **single final Test Set evaluation** (Lab 4!) for **Table 1** and finalize Part 2 report section. | Run **single final Test Set evaluation** for **Table 2**, perform full error breakdown (hand vs object, trans vs rot, per-YCB class), and finalize Part 3 report section. | Re-train `ContactNet` on final `hoi_best.pth` (~10 min on Colab), run final Test evaluation for **Table 3** + final **Fig. 5**, and coordinate final LaTeX report merge & proofreading. |

---

### 5.3 Detailed Individual Responsibilities

#### 1. Nello — Data Pipeline, Colab Infrastructure & Qualitative Visualization Lead
- **Git Branch:** `feat/data-and-viz` | **W&B Run Prefix:** `p1_data_` / `viz_`
- **Owned Files:** `notebooks/colab_runner.ipynb`, `data/`, `scripts/prepare_splits.py`, `scripts/pack_colab_crops.py`, `scripts/inspect_dataset.py`, `scripts/cache_vit_features.py`, `utils/mano_utils.py`, `utils/visualization.py`, `configs/splits/`.
- **Exact To-Do List:**
  1. **Wave 1 (Critical Path for Gate 1):**
     - Create shared Google Drive folder `MyDrive/HOI_AML_2026/{raw,preprocessed,checkpoints,figures}` and share edit access with Riccardo, Alessio, and Francesco.
     - Upload `20200709-subject-01.tar.gz`, `calibration.tar.gz`, `models.tar.gz` (from DexYCB), `MANO_RIGHT.pkl`/`MANO_LEFT.pkl` (from MANO), and pretrained HaMeR weights.
     - Run `notebooks/colab_runner.ipynb` Cells 1–5 on Colab T4: verify `check_env.py`, confirm MANO GT reconstruction error `< 1 mm`, generate `valid_frames.parquet` + `contact_maps.npz` + `dexycb_s01_valid_crops.tar`.
     - Commit the generated `configs/splits/{train,val,test}_seqs.json` & `split_summary.json` to `dev` so the whole team locks onto the exact same `s0`-unseen 80/10/10 split.
     - Run `scripts/inspect_dataset.py` to generate **Figure 2** and dataset filtering/visibility/contact distribution plots.
  2. **Wave 2 *(Tooling, LaTeX Template & Colab Runner MERGED on `dev`)*:**
     - [x] `scripts/render_qualitative.py` + Z-sorted `render_hoi_scene_overlay` (`alpha=0.65`) implemented and verified on Validation GT (`--mode gt-verify`).
     - [x] `scripts/cache_vit_features.py` implemented (optional fast ViT-H caching for Track 3/4 ablations).
     - [x] Shared Overleaf LaTeX template (`report/`), complete **Report Section 2 (Dataset & Preprocessing)**, and updated `notebooks/colab_runner.ipynb` (Wave 2 & Wave 3 cells for all 4 tracks) merged onto `dev`.
     - [ ] Inspect early MVP predictions from Alessio (`--mode compare`) to spot systematic failure modes (depth bias, left/right disparity, severe occlusions, interpenetration).
  3. **Wave 3 & Report:**
     - [ ] Render final **Figure 4** comparisons (both best predictions and failure cases) from `hoi_best.pth` on Test.
     - [ ] Run the fresh-runtime Colab reproducibility audit (`pytest tests/`, training smoke test, single `--split test` pass) and add Phase 1 PNGs + final Fig. 4 to `report/figures/`.

---

#### 2. Riccardo — HaMeR Benchmark & Evaluation Lead
- **Git Branch:** `feat/part2-hamer` | **W&B Run Prefix:** `p2_hamer_`
- **Owned Files:** `models/hamer_wrapper.py`, `models/hamer_trainer.py`, `eval.py`, `utils/metrics.py`, `utils/geometry.py`, `configs/hamer_eval.yaml`.
- **Exact To-Do List:**
  1. **Wave 1 *(COMPLETE & MERGED onto `dev`)*:**
     - [x] Integrated official HaMeR (`ViT-H` backbone + Transformer Decoder + chumpy-free MANO) in `models/hamer_wrapper.py`, exposing `extract_vit_features(image)` and `predict_hand(...)`.
     - [x] Implemented calibrated weak-perspective crop → DexYCB full-image camera mapping (`K`, `crop_meta`) and exact left-hand 3D un-flip (verified by analytical round-trip unit tests).
     - [x] Wired `eval.py` to `DexYCBHOIDataset` + `HOIMetricAccumulator` (`hamer_pretrained`, `hamer`, lazy `hoi` & `contact`, Markdown + LaTeX tables, `--save-preds`, wrist XYZ & R/L diagnostics).
     - [x] Verified end-to-end with unit tests (`tests/test_part2_hamer.py`, `tests/test_part2_eval_train.py`, `tests/test_phase1.py`) + frozen-block `.eval()` & configurable `finetune_drop_path_rate` / `--ckpt-prefix` merged on `dev` (PR #4).
  2. **Wave 2 *(Validation COMPLETE — `hamer_ft_best.pth` on shared Drive)*:**
     - [x] Evaluated `HaMeR-pretrained` on all 10 unseen **Validation** scenes (`3,750` frames): `MPVPE=45.28`, `RRV=7.60`, `PAV=3.97`, `AUCV=0.34`, `MPJPE=45.32`, `RRJ=7.91`, `PAJ=4.17`, `AUCJ=0.34`.
     - [x] Fine-tuned `HaMeR` (`partial_vit`, last 4 ViT blocks + decoder, `fp16` + grad checkpointing, W&B `p2_hamer_partial_vit4_ep5`) on Colab T4 → `hamer_ft_best.pth`: `MPVPE=24.74`, `RRV=9.79`, `PAV=4.27`, `AUCV=0.60`, `MPJPE=24.86`, `RRJ=10.14`, `PAJ=4.48`, `AUCJ=0.59`.
     - [ ] Run `eval.py --task hamer --split val --save-preds` on `hamer_ft_best.pth` for full R/L + wrist XYZ diagnostics and Fig. 4 qualitative panels *(optional: `drop_path_rate=0.0` Val re-run)*.
  3. **Wave 3 & Report:**
     - [ ] Run the **single final Test Set evaluation** (`--split test`) for both rows of **Table 1** (and Row 1 of **Table 2**).
     - [ ] Write **Report Section 3 (HaMeR Benchmark on DexYCB)** (`report/sections/03_hamer_benchmark.tex`) — analyzing generalization vs. domain adaptation and the significance of our `s0`-unseen evaluation split.

---

#### 3. Alessio — HOI Modeling, Multi-Task Losses & Ablations Lead
- **Git Branch:** `feat/part3-hoi` | **W&B Run Prefix:** `p3_hoi_`
- **Owned Files:** `models/hoi_net.py`, `models/mano_diff.py`, `models/losses.py`, `models/hoi_trainer.py`, `train.py`, `configs/hoi_baseline.yaml`, `configs/hoi_improved.yaml`.
- **Exact To-Do List:**
  1. **Wave 1 *(COMPLETE & MERGED onto `dev` via PR #9)*:**
     - [x] Implemented `HOINet` (`models/hoi_net.py`) & `DifferentiableDexYCBMano` (`models/mano_diff.py`) honoring `LATENT_DIM = 512`, `extract_shared_features`, 3-arg `eval.py` contract, CLIFF pinhole back-projection, `hand_residual`, and continuous 6D object rotation (`canonical_right_hand: false`).
     - [x] Implemented `HOIMultiTaskLoss` (`models/losses.py`): MSE baseline terms + Smooth-L1, antipodal-safe rotation, differentiable 256-point YCB `ADD` loss, 2D reprojection, and L1 penetration penalty (`w_penetration=25.0`).
     - [x] Implemented `models/hoi_trainer.py` + `train.py --task hoi` with `fp16` AMP, NaN guard, fast zero-JPEG `CachedFeatureDataset`, lightweight atomic checkpoints + `--resume`, W&B logging, and full unit tests (`tests/test_part3_hoi.py`).
  2. **Wave 2 *(Colab Training IN PROGRESS)*:**
     - [ ] **Priority 1:** Train **HOI MVP baseline** (`configs/hoi_baseline.yaml`) on Colab T4 → save `hoi_mvp.pth` to Drive & run `eval.py --split val --save-preds` (immediately unblocks Francesco's `ContactNet` ablations!).
     - [ ] **Priority 2:** Train **HOI improved** (`configs/hoi_improved.yaml`) + Val ablations (logged on W&B `p3_hoi_*`) until **all 10 metrics beat the Table 2 Baseline** → save `hoi_best.pth` (**opens Gate 2**).
  3. **Wave 3 & Report:**
     - [ ] Run the **single final Test Set evaluation** for **Table 2** (`Your model` vs. `Baseline` vs. `HaMeR-pretrained`).
     - [ ] Perform quantitative error analysis (hand vs. object error, global translation vs. root-relative vs. Procrustes pose, rotation vs. translation on `ADD`, per-object breakdown) and write **Report Section 4** (`report/sections/04_hoi_model.tex`).

---

#### 4. Francesco — ContactNet Extension, Literature Review & Report Lead
- **Git Branch:** `feat/part4-contact` | **W&B Run Prefix:** `p4_contact_`
- **Owned Files:** `models/contact_net.py`, `models/contact_trainer.py`, `configs/contact_net.yaml`, `scripts/visualize_contacts.py`, `report/` (Literature Review, Section 5, TikZ diagrams).
- **Exact To-Do List:**
  1. **Wave 1 *(COMPLETE & MERGED onto `dev` via PRs #6 & #8)*:**
     - [x] Drafted **Section 1 (Literature Review)** (`report/sections/01_introduction.tex`, 36 references in `references.bib`), **Section 5 method** (`report/sections/05_contact_extension.tex`), and vector TikZ architecture diagrams (`report/diagrams/{hoinet,contactnet}.tex`).
     - [x] Implemented `ContactNet` (`models/contact_net.py`, auto-rebuilding frozen `HOINet` from `ckpt["model_cfg"]` with `attach_mano=False`, `canonical_right_hand: false`, prior bias init `logit(0.1055)`, optional object embedding & relative-pose fusion).
     - [x] Implemented imbalance-aware losses (`bce`, `weighted_bce` scalar & per-vertex, `focal_dice`), standalone trainer (`python -m models.contact_trainer` with feature caching & Val-only $\tau$ sweep), headless **Figure 5** renderer (`scripts/visualize_contacts.py`), and 72 passing unit tests (`tests/test_part4_contact.py`).
  2. **Wave 2 *(Ready — Waiting for Alessio's `hoi_mvp.pth` on Drive)*:**
     - [ ] Train `ContactNet` on Colab T4 using Alessio's frozen `hoi_mvp.pth` (~5–10 min/run thanks to feature caching!).
     - [ ] Run Val ablations comparing `bce` vs. `weighted_bce` (scalar/per-vertex) vs. `focal_dice` + feature ablations and sweep $\tau \in [0.10, 0.90]$ (`report/tables/table3b_contact_ablation.tex`).
  3. **Wave 3 & Report *(After Gate 2: `hoi_best.pth`)*:**
     - [ ] Re-train winning `ContactNet` config on final `hoi_best.pth` (~10 min on Colab), evaluate once on `--split test` at $\tau^\star$ for **Table 3** (`Precision`, `Recall`, `F1-Score`, `IoU`) + render final **Figure 5**.
     - [ ] Complete **Report Section 5** results + **Conclusions**, and coordinate final team proofreading pass across all sections.

---

### 5.4 Team Git, Google Drive & W&B Coordination Rules (Lab 3 & Lab 4)

1. **Zero-conflict Git workflow:** Each member works exclusively on their dedicated branch (`feat/data-and-viz`, `feat/part2-hamer`, `feat/part3-hoi`, `feat/part4-contact`), opens short Pull Requests into `dev`, and pulls `dev` daily.
2. **Never commit datasets or checkpoints:** Always verify `git status` before pushing (`.tar.gz`, `.pth`, `.npz`, `.pkl`, `dataset/` must remain ignored).
3. **Shared Drive discipline:** Never overwrite a teammate's checkpoint — name files clearly (`hamer_ft_best.pth`, `hoi_mvp.pth`, `hoi_best.pth`, `contact_best.pth`).
4. **Shared W&B dashboard (`hoi-aml-2026`):** Log config, git commit hash, and train/val curves on every run using your track prefix (`p2_hamer_`, `p3_hoi_`, `p4_contact_`).
5. **Strict Test Set Hygiene (Lab 4):** Do **not** run `--split test` during Wave 2 tuning; all 4 tracks evaluate on `test` **only once in Wave 3** for the final report tables.
