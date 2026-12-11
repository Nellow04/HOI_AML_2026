# HOI_AML_2026 — Estimating Poses of Hands Interacting with Objects Using Transformers

Advanced Machine Learning (A.Y. 2026/27 — Politecnico di Torino) team project extending **HaMeR** (*Reconstructing Hands in 3D with Transformers*, Pavlakos et al., CVPR 2024) to 3D **Hand-Object Interaction (HOI)** pose and contact estimation on **DexYCB** (10% subset: `20200709-subject-01`).

- **Finalized Action Plan & 4-Person Role Split:** [ACTION_PLAN.md](ACTION_PLAN.md)
- **Open Questions for the TA (Stephany Ortuño):** [Docs/TA_QUESTIONS.md](Docs/TA_QUESTIONS.md)
- **Answered TA Q&A Log:** [Docs/Q&A.txt](Docs/Q&A.txt)

---

## Repository Structure (Aligned with Lab 3 `lab-project-skeleton`)

```text
HOI_AML_2026/
├── configs/            # Colab-first YAML configs & deterministic s0-unseen 80/10/10 splits
├── data/               # PyTorch Dataset, DataLoader, extended augmentations, Active Object filter
├── dataset/            # [GITIGNORED] Local/Colab extracted data, calibration, YCB meshes, MANO
├── checkpoints/        # [GITIGNORED] Pretrained HaMeR & trained model weights (.pth)
├── models/             # HaMeR wrapper, HOI multi-head architecture, ContactNet, losses
├── utils/              # Config loader, seeding/AMP, metrics, geometry, MANO, visualization
├── scripts/            # Env check, s0 split generator, Colab crop packager, inspection scripts
├── notebooks/          # Google Colab runner & data inspection notebooks
├── train.py            # Unified training entrypoint (--profile colab_t4, --resume, W&B)
├── eval.py             # Unified evaluation entrypoint (val / final test)
└── requirements.txt    # Portable Python dependencies
```

---

## Colab-First Workflow (Lab 3 Standard)

All training and evaluation runs are designed for **Google Colab GPU** (`--profile colab_t4` by default, T4 16 GB VRAM), using **GitHub** for code, **Google Drive** for persistent storage (raw archives + checkpoints), **Colab local SSD (`/content/data/`)** for fast I/O, and **Weights & Biases** for shared experiment tracking.

### 1. Shared Google Drive Layout (NEVER commit assets to Git!)

Place external assets once inside a shared team Google Drive folder (`MyDrive/HOI_AML_2026/`):

```text
MyDrive/HOI_AML_2026/
├── raw/
│   ├── 20200709-subject-01.tar.gz   # Course dataset (~11.6 GB)
│   ├── calibration.tar.gz           # From https://dex-ycb.github.io/ (intrinsics, extrinsics, betas)
│   ├── models.tar.gz                # From https://dex-ycb.github.io/ (20 YCB 3D .obj meshes)
│   ├── mano/                        # MANO_RIGHT.pkl & MANO_LEFT.pkl from https://mano.is.tue.mpg.de/
│   └── hamer_ckpt/                  # Pretrained HaMeR weights from https://github.com/geopavlakos/hamer
├── preprocessed/
│   └── dexycb_s01_valid_crops.tar   # Compact (~1-2 GB) filtered crops archive created in Phase 1
└── checkpoints/                     # Persistent .pth checkpoints saved every epoch (--resume safe)
```

### 2. Running on Google Colab

At the start of each Colab GPU session (automated in `notebooks/colab_runner.ipynb`):

```bash
# 1) Clone/pull repo & install dependencies
git clone -b dev https://github.com/Nellow04/HOI_AML_2026.git
cd HOI_AML_2026
pip install -r requirements.txt

# 2) Stage data from Google Drive to fast local Colab SSD (/content/data)
export DEXYCB_DIR=/content/data/dexycb
export MANO_DIR=/content/data/mano
export HAMER_CKPT_DIR=/content/data/hamer_ckpt
export OUTPUT_DIR=/content/drive/MyDrive/HOI_AML_2026/checkpoints

# 3) Verify environment & assets
python scripts/check_env.py --profile colab_t4
```

### 3. Optional Local Setup (Development / Smoke Testing)

```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux / macOS:      source .venv/bin/activate

pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
python scripts/check_env.py --profile local_3070
```

---

## Key Dataset & Experimental Rules

- **HaMeR-Unseen 80/10/10 Split (`configs/splits/` — Gate 1 OPEN):** `20200709-subject-01` has 100 scenes (20 objects × 5 trials, 58,160 total frames). The 80 `s0`-seen scenes (`40R/40L`) form **Train (`30,479` valid frames, 80.7%)**; the 20 unseen scenes are split evenly into **Val (`10` scenes, `5R/5L`, `3,750` valid frames, 9.9%)** and **Test (`10` scenes, `5R/5L`, `3,552` valid frames, 9.4%)**.
- **Frame Validity Filter (`37,781` valid active-contact frames; `10.55%` mean contact vertex ratio):** `joint_3d != -1` **AND** 3D hand-object mesh distance $\le 5.0$ mm **AND** $\ge 1$ 2D hand joint inside `[0, 640) × [0, 480)`. Pre-packed in `MyDrive/HOI_AML_2026/preprocessed/dexycb_s01_valid_crops.tar` (`1.18 GB`).
- **Extended Pose-Safe Augmentations (Train only):** `ColorJitter`, `GaussianBlur`, `GaussianNoise`, `RandomAdjustSharpness`, `RandomGrayscale`, `RandomErasing`, and `RandomCropBBoxJitter`.
- **Test Set Hygiene (Lab 4):** Tune strictly on `train` + `val`; run `test` **only once at the end**.
- **Git Safety (Lab 3):** Never stage or push `.tar.gz`, `.pth`, `.npz`, `.pkl`, or `dataset/` files.
