# HOI_AML_2026 — Estimating Poses of Hands Interacting with Objects Using Transformers

Advanced Machine Learning (A.A. 2026/27 — Politecnico di Torino) team project extending **HaMeR** (*Reconstructing Hands in 3D with Transformers*, Pavlakos et al., CVPR 2024) to 3D **Hand-Object Interaction (HOI)** pose and contact estimation on **DexYCB** (10% subset: `20200709-subject-01`).

- **Roadmap completa e divisione ruoli (4 persone):** [ACTION_PLAN.md](ACTION_PLAN.md)
- **Domande aperte per il Tutor (Stephany Ortuño):** [Docs/TA_QUESTIONS.md](Docs/TA_QUESTIONS.md)
- **Q&A già risposte dal Tutor:** [Docs/Q&A.txt](Docs/Q&A.txt)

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

## Hardware-Agnostic Setup (Local PC / PoliTO HPC Cluster / Colab)

Il codice è progettato per girare **senza modifiche** su qualsiasi macchina tramite i profili hardware in `configs/base.yaml` (`--profile local_3070`, `colab_t4`, `cluster_hpc`, `cpu_debug`) e variabili d'ambiente per i percorsi dei dati.

### 1. Ambiente Python & PyTorch CUDA

Consigliato **Python 3.10** (massima compatibilità con HaMeR/MANO) in un ambiente virtuale dedicato:

```bash
# Crea e attiva l'ambiente virtuale (esempio con venv o conda/module su Cluster)
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux / HPC / Colab: source .venv/bin/activate

# 1) Installa PyTorch con CUDA adatto alla tua macchina (es. CUDA 12.4):
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# 2) Installa le dipendenze comuni del progetto:
pip install -r requirements.txt
```

### 2. Asset Esterni (NON committare MAI su Git!)

Posiziona i dati locali in `dataset/` e `checkpoints/` (oppure imposta `DEXYCB_DIR`, `MANO_DIR`, `HAMER_CKPT_DIR` su Cluster/Colab):

1. **DexYCB Subject-01 (~12 GB):** estrai `20200709-subject-01.tar.gz` in `dataset/dexycb/20200709-subject-01/`.
2. **DexYCB Calibration & YCB Models:** scarica `calibration.tar.gz` e `models.tar.gz` da [dex-ycb.github.io](https://dex-ycb.github.io/) ed estraili in `dataset/dexycb/calibration/` e `dataset/dexycb/models/`.
3. **Modelli MANO:** registrati gratuitamente (account PoliTO) su [mano.is.tue.mpg.de](https://mano.is.tue.mpg.de/) e copia `MANO_RIGHT.pkl` e `MANO_LEFT.pkl` in `dataset/mano/`.
4. **HaMeR Pretrained Checkpoint:** scarica i pesi pre-addestrati da [github.com/geopavlakos/hamer](https://github.com/geopavlakos/hamer) in `checkpoints/hamer/`.

### 3. Verifica Fase 0

Esegui lo script di controllo ambiente prima di iniziare a sviluppare:

```bash
python scripts/check_env.py
# Oppure specificando il profilo HPC/Colab:
python scripts/check_env.py --profile cluster_hpc
```

---

## Regole di Collaborazione Team (Git & W&B — Lab 3)

- **Mai pushare dataset o pesi (`.tar.gz`, `.pth`, `.npz`, `.pkl`):** verifica sempre `git status` prima di ogni commit.
- **Branch per feature:** lavora su un branch dedicato (es. `feat/data-pipeline`, `feat/metrics`) e fai merge su `dev`/`main` dopo revisione.
- **Experiment Tracking (W&B):** tutte le run di training vanno loggate sul progetto condiviso **Weights & Biases** (`hoi-aml-2026`). Su nodi HPC senza internet usa `--wandb-offline` e sincronizza dopo con `wandb sync`.
- **Test Set Hygiene (Lab 4):** tuning iperparametri e ablation solo su `train` + `val`; `test` si esegue **una sola volta alla fine**.
