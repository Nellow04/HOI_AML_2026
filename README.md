# HOI_AML_2026 — Estimating Poses of Hands Interacting with Objects Using Transformers

Advanced Machine Learning (A.Y. 2026/27 — Politecnico di Torino) team project extending **HaMeR** (*Reconstructing Hands in 3D with Transformers*, Pavlakos et al., CVPR 2024) to 3D **Hand-Object Interaction (HOI)** pose and contact estimation on **DexYCB** (10% subset: `20200709-subject-01`).

- **Full Action Plan & 4-Person Role Split:** [ACTION_PLAN.md](ACTION_PLAN.md)
- **Open Questions for the TA (Stephany Ortuño):** [Docs/TA_QUESTIONS.md](Docs/TA_QUESTIONS.md)
- **Answered TA Q&A Log:** [Docs/Q&A.txt](Docs/Q&A.txt)

---

## Repository Structure (Aligned with Lab 3 `lab-project-skeleton`)

```text
HOI_AML_2026/
├── configs/            # Hardware-agnostic YAML configs & fixed 80/10/10 splits
├── data/               # PyTorch Dataset, DataLoader, transforms, Active Object filtering
├── dataset/            # [GITIGNORED] Local DexYCB data, calibration, YCB meshes, MANO
├── checkpoints/        # [GITIGNORED] Pretrained HaMeR & trained model weights (.pth)
├── models/             # HaMeR wrapper, HOI multi-head architecture, ContactNet, losses
├── utils/              # Config loader, seeding, metrics, geometry, MANO, visualization
├── scripts/            # Environment check, split preparation, inspection scripts
├── notebooks/          # Inspection & Google Colab launcher notebooks
├── train.py            # Unified training entrypoint (W&B + AMP + hardware profiles)
├── eval.py             # Unified evaluation entrypoint (val / final test)
└── requirements.txt    # Portable Python dependencies
```

---

## Hardware-Agnostic Setup (PoliTO HPC Cluster / Local PC / Colab)

The codebase runs **without modification** across compute targets via hardware profiles in `configs/base.yaml` (`--profile cluster_hpc`, `colab_t4`, `local_3070`, `cpu_debug`) and environment variables for dataset/checkpoint paths.

### 1. Python Virtual Environment & PyTorch CUDA

**Python 3.10** is recommended for full compatibility with HaMeR/MANO inside an isolated virtual environment:

```bash
# Create and activate a virtual environment (or conda/module on HPC Cluster)
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux / HPC / Colab: source .venv/bin/activate

# 1) Install PyTorch + TorchVision with the CUDA version matching your machine:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# 2) Install core project dependencies:
pip install -r requirements.txt
```

### 2. External Assets (NEVER commit to Git!)

Place local assets under `dataset/` and `checkpoints/` (or set `DEXYCB_DIR`, `MANO_DIR`, `HAMER_CKPT_DIR` on HPC Cluster / Colab):

1. **DexYCB Subject-01 (~12 GB):** extract `20200709-subject-01.tar.gz` into `dataset/dexycb/20200709-subject-01/`.
2. **DexYCB Calibration & YCB Models:** download `calibration.tar.gz` and `models.tar.gz` from [dex-ycb.github.io](https://dex-ycb.github.io/) and extract into `dataset/dexycb/calibration/` and `dataset/dexycb/models/`.
3. **MANO Hand Models:** register for free (PoliTO academic account) on [mano.is.tue.mpg.de](https://mano.is.tue.mpg.de/) and place `MANO_RIGHT.pkl` and `MANO_LEFT.pkl` into `dataset/mano/`.
4. **Pretrained HaMeR Checkpoint:** download pretrained weights from [github.com/geopavlakos/hamer](https://github.com/geopavlakos/hamer) into `checkpoints/hamer/`.

### 3. Phase 0 Environment Check

Run the cross-platform check script before developing or training:

```bash
python scripts/check_env.py
# Or with a specific hardware profile:
python scripts/check_env.py --profile cluster_hpc
```

---

## Team Collaboration Rules (Git & W&B — Lab 3)

- **Never push datasets or model weights (`.tar.gz`, `.pth`, `.npz`, `.pkl`):** always run `git status` before committing.
- **Feature branches:** work on dedicated branches (e.g., `feat/data-pipeline`, `feat/metrics`) and merge into `dev`/`main` via Pull Requests.
- **Experiment Tracking (W&B):** log all training runs to the shared **Weights & Biases** project (`hoi-aml-2026`). On HPC compute nodes without outbound internet, pass `--wandb-offline` and sync afterward via `wandb sync`.
- **Test Set Hygiene (Lab 4):** tune hyperparameters and run ablations strictly on `train` + `val`; evaluate on `test` **only once at the end**.
