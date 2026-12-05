# Piano d'Azione — Progetto HOI_AML_2026

> **Titolo:** *Estimating Poses of Hands Interacting with Objects Using Transformers*  
> **Corso:** Advanced Machine Learning (A.A. 2026/27 — PoliTO, VANDAL Lab)  
> **TA:** Stephany Ortuño (Ricevimento settimanale: Mercoledì 17:00–18:00 — `https://meet.google.com/haq-dbod-cpp`)  
> **Reference Paper:** HaMeR — *Reconstructing Hands in 3D with Transformers* (Pavlakos et al., CVPR 2024)  
> **Team:** 4 persone  
> **Strategia Compute (Hardware-Agnostic):** Il codice supporta senza modifiche **Cluster HPC PoliTO** (`--profile cluster_hpc`), **PC locale RTX 3070 8 GB / 16 GB RAM** (`--profile local_3070`) e **Google Colab / Kaggle** (`--profile colab_t4`) tramite `configs/base.yaml` e variabili d'ambiente (`DEXYCB_DIR`, `MANO_DIR`, `HAMER_CKPT_DIR`).

---

## 0. Riepilogo Rapido dei Vincoli Chiave (da Specifica, Q&A e Lab)

Prima di iniziare, ogni membro del team deve avere chiari questi punti verificati direttamente sui documenti del corso:

1. **Metodologia richiesta nei Lab (`Docs/Labs`):**
   - **Lab 1 & 2:** `torch.utils.data.Dataset` custom (`__init__`, `__len__`, `__getitem__`), `DataLoader`, `torchvision.transforms` separate tra `train` e `val`/`test`, `nn.Module` modulari, loop espliciti `train_loop` / `val_loop`, salvataggio pesi tramite `torch.save(model.state_dict(), ...)`.
   - **Lab 3 (Project Skeleton ufficiale):** struttura standard con `checkpoints/`, `data/`, `dataset/`, `models/`, `utils/`, `train.py`, `eval.py`, `requirements.txt`, `.gitignore`. Tracciamento esperimenti con **Weights & Biases (`wandb`)**, ambiente virtuale isolato (`venv`/`conda`), commit Git piccoli e incrementali. **REGOLA FERREA: mai pushare dataset o checkpoint su GitHub!**
   - **Lab 4 (Hygiene sperimentale):** tuning degli iperparametri (`lr`, `batch_size`, `weight_decay`, architettura, pesi delle loss) **solo su Train + Validation**; il **Test Set si tocca una sola volta alla fine** per generare le tabelle finali.
   - **Lab 5 & 6 (Transfer Learning & ViT):** riutilizzo backbone Vision Transformer pre-addestrato congelato (`requires_grad = False`) con nuove prediction head specializzate.
2. **Conferme già ottenute dal Tutor (`Docs/Q&A.txt`):**
   - **Active Object:** calcolato usando la **distanza 3D tra mesh** (mano vs oggetto) con soglia **2–5 mm**.
   - **Split 80 / 10 / 10:** da fare **per video (sequenza)** sul dataset fornito (`20200709-subject-01.tar.gz`) per evitare data leakage tra frame adiacenti.
   - **Data Augmentation:** applicata **solo allo split di training**.
   - **Calibrazione camera:** scaricare la cartella `calibration/` dal dataset DexYCB originale (`https://dex-ycb.github.io/`).
3. **Estensione scelta (più semplice, veloce e compatibile con 8 GB VRAM):**
   - **Contact Pose Estimation (`ContactNet`)** — Ref. [8]: congela completamente il modello HOI addestrato in Parte 3 e allena una leggera testa MLP sui 778 vertici MANO usando la **stessa pipeline di distanza 3D mesh-to-mesh ($\le 5$ mm)** già sviluppata nella Parte 1 per l'Active Object!

---

## 1. Struttura della Repository (Allineata a Lab 3)

La nostra repository segue esattamente lo scheletro di **Lab 3** (`lab-project-skeleton`), esteso in modo pulito per supportare le 4 fasi del progetto e il lavoro in parallelo di 4 persone:

```text
HOI_AML_2026/
├── ACTION_PLAN.md              # Questo documento (roadmap condivisa)
├── README.md                   # Istruzioni di setup, download asset e riproduzione risultati
├── requirements.txt            # Dipendenze Python bloccate (riproducibilità)
├── .gitignore                  # CRITICO: esclude dataset, .tar.gz, checkpoints, wandb, venv
│
├── Docs/                       # Materiale del corso (già presente; Docs/dataset/ gitignored!)
│   ├── Labs/
│   ├── Reference papers/
│   ├── Q&A.txt
│   ├── TA_QUESTIONS.md         # Domande pronte per il tutor Stephany Ortuño
│   └── dataset/                # [GITIGNORED] archivio 20200709-subject-01.tar.gz
│
├── configs/                    # Configurazioni esperimenti (YAML/JSON) + split fissi
│   ├── base.yaml               # Config hardware-agnostic + profili (local_3070, colab_t4, cluster_hpc)
│   ├── splits/                 # train_seqs.json, val_seqs.json, test_seqs.json (COMMITTATI!)
│   ├── hamer_eval.yaml
│   ├── hoi_baseline.yaml
│   ├── hoi_improved.yaml
│   └── contact_net.yaml
│
├── dataset/                    # [GITIGNORED] Dataset estratto e asset esterni locali
│   ├── dexycb/
│   │   ├── 20200709-subject-01/    # Estratto da 20200709-subject-01.tar.gz (~12 GB)
│   │   ├── calibration/            # Da DexYCB originale (intrinsics, extrinsics, mano betas)
│   │   └── models/                 # Da DexYCB originale (20 mesh 3D .obj degli oggetti YCB)
│   ├── mano/                       # MANO_RIGHT.pkl, MANO_LEFT.pkl (da mano.is.tue.mpg.de)
│   └── cache/                      # Eventuali feature ViT-H pre-estratte / indici parquet
│
├── checkpoints/                # [GITIGNORED] Pesi scaricati (HaMeR) e checkpoint addestrati (.pth)
│
├── data/                       # Classi PyTorch Dataset, DataLoader e preprocessing
│   ├── __init__.py
│   ├── dexycb_dataset.py       # DexYCBHOIDataset (RGB, Depth, MANO, 6D obj, bbox, intrinsics)
│   ├── transforms.py           # Crop centrato mano, flip left->right, ColorJitter, GaussianBlur
│   └── active_object.py        # Preprocessing: distanza 3D mano-oggetto (2-5 mm) & contact maps
│
├── models/                     # Architetture PyTorch (nn.Module)
│   ├── __init__.py
│   ├── hamer_wrapper.py        # Interfaccia a HaMeR (ViT-H backbone + Transformer Decoder + MANO)
│   ├── hoi_net.py              # Parte 3: ViT-H frozen + pooling/proj + 2 Hand Heads + Object Head
│   ├── contact_net.py          # Parte 4: Frozen HOI + MLP Contact Head (778 logits)
│   └── losses.py               # Multi-task HOI loss (mesh, joints, obj trans/quat, rel trans) + BCE/Focal
│
├── utils/                      # Moduli di supporto condivisi
│   ├── __init__.py
│   ├── config.py               # Loader YAML + profili hardware + espansione env vars
│   ├── seed.py                 # Determinismo (torch, numpy, random), device/AMP + helper W&B (online/offline)
│   ├── metrics.py              # Tutte le 10 metriche (MPVPE..AUCJ, ADD, PD) + Precision/Recall/F1/IoU
│   ├── geometry.py             # Quaternioni, rotazioni, proiezione 3D->2D, allineamento Procrustes
│   ├── mano_utils.py           # Conversione pose_m (51D PCA DexYCB) <-> vertici/joint 3D MANO
│   └── visualization.py        # Plot ispezione (Fig. 2), overlay mesh trasparenti alpha=0.65 (Fig. 4), contatti (Fig. 5)
│
├── scripts/                    # Script one-off di preparazione e ispezione
│   ├── check_env.py            # Sanity check Phase 0 (Python, CUDA, dipendenze, asset DexYCB/MANO/HaMeR)
│   ├── prepare_splits.py       # Genera split 80/10/10 per video + tabella indice contatti
│   ├── inspect_dataset.py      # Genera figure stile Fig. 2 e statistiche del dataset
│   └── cache_vit_features.py   # [Opzionale] Pre-estrae feature ViT-H per ablation rapide
│
├── notebooks/                  # Notebook Colab/Jupyter leggeri (ispezione & lancio su Colab se serve)
│   ├── 01_data_inspection.ipynb
│   └── colab_runner.ipynb
│
├── train.py                    # Entrypoint unificato training (Parte 2, Parte 3, Parte 4) + W&B
└── eval.py                     # Entrypoint valutazione finale + esportazione tabelle (Tab. 1, 2, 3)
```

---

## 2. Schema Reale del Dataset (Verificato su `20200709-subject-01.tar.gz`)

L'archivio scaricato (`11.56 GB`) corrisponde a **Subject 01** di DexYCB (10% del dataset completo):
- **Gerarchia interna:** `20200709-subject-01/<sequenza_video>/<camera_serial>/`
  - **8 camere sincronizzate** per ogni sequenza (`836212060125`, `839512060362`, `840412060917`, `841412060263`, `932122060857`, `932122060861`, `932122061900`, `932122062010`).
  - `meta.yml`: contiene `serials`, `num_frames`, `extrinsics`, `ycb_ids`, `ycb_grasp_ind`, `mano_sides` (`right`/`left`), `mano_calib` (riferimento ai parametri $\beta$ in `calibration/`).
  - Per ogni frame `XXXXXX`:
    - `color_XXXXXX.jpg`: RGB `480×640`.
    - `aligned_depth_to_color_XXXXXX.png`: Depth 16-bit in mm (`480×640`).
    - `labels_XXXXXX.npz`:
      - `seg` `(480, 640) uint8`: `0`=sfondo, `1..21`=YCB object ID, `255`=mano.
      - `pose_y` `(N_obj, 3, 4) float32`: matrici `[R | t]` degli oggetti in coordinate camera (**metri**).
      - `pose_m` `(1, 51) float32`: posa MANO in spazio PCA DexYCB (`3` orientamento globale + `45` componenti PCA con `use_pca=True, flat_hand_mean=False` + `3` traslazione globale in **metri**).
      - `joint_3d` `(1, 21, 3) float32`: 21 joint 3D in **metri** (tutti `-1` se mano assente).
      - `joint_2d` `(1, 21, 2) float32`: 21 joint 2D in pixel (attenzione: alcuni joint possono uscire leggermente dal bordo `640×480`!).

> **Attenzione unità di misura:** DexYCB memorizza coordinate 3D in **metri**, mentre **tutte le metriche di valutazione** (`MPVPE`, `MPJPE`, `ADD`, `PD`, soglie `2–5 mm`, `AUC 0–50 mm`) sono in **millimetri (`× 1000`)**.

---

## 3. Strategia Compute Hardware-Agnostic (Cluster HPC / Locale / Colab)

Non ci vincoliamo a un'unica macchina: tutta la codebase usa `pathlib.Path`, variabili d'ambiente (`DEXYCB_DIR`, `MANO_DIR`, `HAMER_CKPT_DIR`, `OUTPUT_DIR`) e profili hardware centralizzati in `configs/base.yaml`. Passare dal PC locale al Cluster HPC PoliTO o a Colab richiede solo il flag `--profile`:

| Profilo (`--profile`) | Ambiente target | `batch_size` × `grad_accum` | `num_workers` | Precisione AMP | W&B |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `cluster_hpc` | **Cluster HPC PoliTO** (V100/A100 32–80 GB, Linux/SLURM) | `64 × 1` | `6` | `bf16` (auto-fallback `fp16`) | `--wandb-offline` su nodi senza rete |
| `colab_t4` | **Google Colab / Kaggle** (T4/P100 16 GB, Linux) | `32 × 1` | `2` | `fp16` | `online` |
| `local_3070` | **PC Locale** (RTX 3070 8 GB, 16 GB RAM, Windows) | `16 × 2` (eff. 32) | `2` | `fp16` | `online` |
| `cpu_debug` | **Smoke test / debug rapido** (qualsiasi laptop senza GPU) | `4 × 1` | `0` | `fp32` | `--no-wandb` |

### Note ingegneristiche valide su tutti gli ambienti
1. **Ambiente Python dedicato (NO Python globale):** usare **Python 3.10** (consigliato per compatibilità con `HaMeR`, `smplx`, `trimesh`) con PyTorch CUDA adatto alla macchina target. Verificare sempre con `python scripts/check_env.py`.
2. **Mixed Precision & Gradient Accumulation:** attivi via `utils/seed.py` -> stessa batch size effettiva e stessa convergenza su GPU da 8 GB, 16 GB o 80 GB.
3. **Parte 2B (Training HaMeR — `ViT-H` ~630M param):** se otteniamo accesso al Cluster PoliTO (32–80 GB VRAM) possiamo fare full fine-tuning comodamente; su GPU da 8–16 GB usiamo fine-tuning del Decoder Head / LoRA (o `fp16` + `gradient_checkpointing` + `AdamW8bit`).
4. **Parte 3 (HOI Model — `ViT-H` congelato) & Parte 4 (`ContactNet`):** girano velocemente su qualsiasi GPU (anche 8 GB VRAM) e su Cluster permettono sweep/ablation molto più ampi. Il caching opzionale delle feature `ViT-H` accelera comunque le ablation su qualsiasi macchina.
5. **RAM discipline:** lazy loading dei frame da disco via indice leggero (`parquet`/`csv`, < 50 MB), mai caricare le immagini in RAM.

---

## 4. Roadmap Fase per Fase (Fasi 0 → 5)

### FASE 0 — Setup Ambiente, Sicurezza Git & Asset Esterni *(IN CORSO)*

**Checklist operativa Fase 0:**
- [x] **0.1 Creare `.gitignore`** nella root per escludere `dataset/`, `Docs/dataset/`, `*.tar.gz`, `checkpoints/`, `wandb/`, `.venv/` *(COMPLETATO — archivio da 11.56 GB protetto!)*.
- [x] **0.2 Creare la struttura delle cartelle (Lab 3) + configurazione hardware-agnostic:** `configs/base.yaml`, `utils/config.py`, `utils/seed.py`, `scripts/check_env.py`, `train.py`, `eval.py`, `requirements.txt`, `README.md` *(COMPLETATO — pronto per `git push` su `dev`!)*.
- [ ] **0.3 Richiedere info/accesso al Cluster HPC PoliTO** (al tutor / pagina HPC PoliTO) e in parallelo preparare un ambiente Python 3.10 + PyTorch CUDA (locale o Cluster/Colab) eseguendo `python scripts/check_env.py`.
- [ ] **0.4 Configurare Weights & Biases (`wandb`):** creare un progetto condiviso di team su W&B (`hoi-aml-2026`) e inserire l'`entity` in `configs/base.yaml`.
- [ ] **0.5 Estrarre Dataset & Scaricare Asset Mancanti** (in `dataset/`, gitignored — oppure su spazio scratch del Cluster con env var `DEXYCB_DIR`):
  - Estrarre `Docs/dataset/20200709-subject-01.tar.gz` in `dataset/dexycb/` (~14 GB liberi su disco).
  - Scaricare da [DexYCB](https://dex-ycb.github.io/) i due pacchetti leggeri mancanti:
    1. `calibration.tar.gz` -> `dataset/dexycb/calibration/` (intrinseci, estrinseci, `mano.yml` con $\beta$).
    2. `models.tar.gz` -> `dataset/dexycb/models/` (le 20 mesh 3D YCB `.obj` / `points.xyz`).
  - Registrarsi gratuitamente (account accademico PoliTO) su [MANO](https://mano.is.tue.mpg.de/) e scaricare `MANO_RIGHT.pkl` e `MANO_LEFT.pkl` -> `dataset/mano/`.
  - Scaricare il codice/checkpoint pre-addestrato di [HaMeR](https://github.com/geopavlakos/hamer) -> `checkpoints/hamer/`.
- [ ] **0.6 Allineare il team sui Lab & Q&A:** tutti leggono `Docs/Labs/Lab3_How_to_setup_a_project_from_scratch_AML_2026_27oct.pdf`, `Docs/Q&A.txt` e portano `Docs/TA_QUESTIONS.md` al ricevimento di mercoledì con Stephany Ortuño.

**Definition of Done Fase 0:** Repo pushata con `.gitignore` attivo e scheletro Lab 3, `python scripts/check_env.py` con tutti `[OK]` sull'ambiente scelto (Cluster o Locale/Colab), W&B collegato.

---

### FASE 1 — Data Inspection, Active Object, Split & Metriche *(Parte Obbligatoria 1)*

**Obiettivi:**
- [ ] **1.1 Ricostruzione GT MANO (`utils/mano_utils.py`):** verificare che i vertici (778) e i joint (21) ricostruiti da `pose_m` (51D) + `betas` (da `calibration/mano_*/mano.yml`) combacino con `joint_3d` in `labels_*.npz` (errore < 1 mm!).
- [ ] **1.2 Identificazione Active Object & Contact Filtering (`data/active_object.py`):**
  - Per ogni frame con mano valida (`joint_3d` non `-1`), trasformare la mesh 3D dell'oggetto `ycb_ids[ycb_grasp_ind]` (e verificare anche gli altri oggetti in scena) usando `pose_y`.
  - Calcolare la distanza 3D minima punto-superficie tra i 778 vertici della mano e la mesh dell'oggetto (es. con `trimesh` / `scipy.spatial.cKDTree` su superficie campionata o `trimesh.proximity.signed_distance`).
  - Marcare il frame come *active contact* se distanza $\le 5$ mm (soglia approvata dal TA: 2–5 mm) e salvare in cache anche la contact mask binaria a 778 vertici (**pronta per Parte 4 `ContactNet`!**).
  - Scartare/gestire i frame senza contatto attivo (confermare esatto comportamento con TA) e riportare le statistiche (quanti frame totali, quanti scartati, distribuzione oggetti YCB e mani destra/sinistra).
- [ ] **1.3 Split 80 / 10 / 10 deterministico per video (`scripts/prepare_splits.py`):**
  - Dividere le sequenze video (`20200709_*`) 80% Train / 10% Val / 10% Test con seed fisso, stratificando per `mano_sides` e `ycb_grasp_ind` dove possibile.
  - Salvare gli elenchi in `configs/splits/` e **committarli su Git** così tutto il team usa lo stesso identico split.
- [ ] **1.4 Classe `DexYCBHOIDataset` & Data Augmentation (`data/dexycb_dataset.py`, `data/transforms.py`):**
  - Crop quadrato centrato sulla mano (usando bbox da `joint_2d` / maschera `seg == 255` con margine per includere parte dell'oggetto interagito!).
  - Gestione **mano sinistra**: specchiare orizzontalmente il crop per uniformare a HaMeR (e ri-specchiare le predizioni 3D/mesh in fase di valutazione, oppure gestire simmetria coerente per mano+oggetto).
  - Augmentation **solo in training**: `ColorJitter`, `GaussianBlur` (attenzione: non applicare crop/flip geometrici casuali senza aggiornare intrinseci e pose 3D!).
  - Restituire anche metadata del crop (`bbox_center`, `bbox_scale`, `intrinsics K`) utili per battere la baseline in Parte 3.
- [ ] **1.5 Visualizzazione Ispezione Dataset (`scripts/inspect_dataset.py`):**
  - Generare grafici stile **Figura 2** della specifica: RGB, Depth (mm), proiezione joint 2D/3D e assi 3D/pose degli oggetti YCB usando gli intrinseci camera.
- [ ] **1.6 Suite Metriche Certificata (`utils/metrics.py`):**
  - Implementare e testare con unit test sintetici tutte le 10 metriche in mm:
    - Vertici (778): `MPVPE`, `RRV`, `PAV`, `AUCV (0–50 mm)`
    - Joint (21): `MPJPE`, `RRJ`, `PAJ`, `AUCJ (0–50 mm)`
    - Oggetto & Fisica: `ADD`, `PD` (Penetration Depth)
  - Implementare anche `Precision`, `Recall`, `F1-Score`, `IoU` per Parte 4.

**Definition of Done Fase 1:** Split 80/10/10 committato, GT MANO verificato (< 1 mm da `joint_3d`), figure di ispezione pronte per il report, `DataLoader` stabile (< 10 GB RAM), tutte le metriche coperte da test.

---

### FASE 2 — HaMeR su DexYCB (`Table 1`) *(Parte Obbligatoria 2)*

**Obiettivi:**
- [ ] **2.1 Valutazione `HaMeR-pretrained` (`eval.py`):**
  - Eseguire inferenza con HaMeR pre-addestrato (`fp16`) sui crop mano di DexYCB.
  - Convertire la traslazione camera del crop di HaMeR nello spazio camera completo di DexYCB tramite intrinseci $K$ (e de-flippare le mani sinistre).
  - Calcolare le 8 metriche mano (`MPVPE`, `RRV`, `PAV`, `AUCV`, `MPJPE`, `RRJ`, `PAJ`, `AUCJ`) -> compilare riga `HaMeR-pretrained` di **Tabella 1** e **Tabella 2**.
- [ ] **2.2 Training / Fine-tuning `HaMeR` su DexYCB (`train.py`):**
  - Seguendo la risposta del Tutor (fine-tuning su RTX 3070 con head/LoRA o full fine-tuning su Colab/Kaggle), addestrare HaMeR sul train set (80%), selezionare il miglior checkpoint sul val set (10%) tracciando tutto su **W&B**, e valutare sul test set (10%).
  - Compilare riga `HaMeR` di **Tabella 1**.
- [ ] **2.3 Analisi Critica (per il Report):**
  - Discutere il trade-off tra `HaMeR-pretrained` (addestrato su 2.7M campioni multi-dataset *incluso DexYCB*, forte generalizzazione e posa locale `PAV`/`PAJ`) vs. `HaMeR` addestrato sul solo 10% DexYCB (adattamento alla camera fissa e traslazione globale di DexYCB vs. rischio overfitting su un solo soggetto).

---

### FASE 3 — Modello HOI Pose Estimation (`Table 2` & `Fig. 4`) *(Parte Obbligatoria 3)*

**Target minimi da battere (Baseline Tabella 2):**

| Metrica | MPVPE ↓ | RRV ↓ | PAV ↓ | AUCV ↑ | MPJPE ↓ | RRJ ↓ | PAJ ↓ | AUCJ ↑ | ADD ↓ | PD ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline** | `72.82` | `64.51` | `8.80` | `0.17` | `57.62` | `21.20` | `11.02` | `0.11` | `96.90` | `2.42` |
| **Obiettivo nostro** | **< 55** | **< 40** | **< 8.5** | **> 0.35** | **< 45** | **< 19** | **< 10.5** | **> 0.35** | **< 70** | **< 2.0** |

**Step operativi:**
- [ ] **3.1 MVP Architettura Baseline (`models/hoi_net.py`):**
  - Backbone `ViT-H` di HaMeR **congelato** -> feature map spaziali -> `AdaptiveAvgPool2d` + shared projection MLP (con LayerNorm + GELU/Dropout).
  - **Hand Head 1 (MLP):** MANO pose/shape + global 3D translation.
  - **Hand Head 2 (MLP):** coordinate 3D relative dei 21 joint.
  - **Object Head (MLP):** `concat(shared_feat, obj_category_embedding)` -> 3D translation + quaternione unitario normalizzato ($q / \|q\|_2$).
  - Loss baseline: MSE su mesh/MANO, joint 3D, traslazione/rotazione oggetto e traslazione relativa mano-oggetto.
- [ ] **3.2 Miglioramenti mirati per battere nettamente la Baseline (Ablation su Validation + W&B):**
  1. **Crop & Camera Conditioning (CLIFF-style):** concatenare alle feature condivise il vettore normalizzato del bounding box `(cx, cy, scale)` e gli intrinseci camera -> abbatte drasticamente l'ambiguità di profondità globale (`MPVPE`, `MPJPE`, `ADD`)!
  2. **Loss antipodal-safe per rotazioni:** sostituire l'MSE ingenuo sui quaternioni con `min(||q - q*||, ||q + q*||)` o loss geodetica `1 - |<q, q*>|` (oppure predire rotazione 6D continua e convertirla in quaternione unitario) + loss diretta sui punti trasformati dell'oggetto (proxy differenziabile di `ADD`!).
  3. **Consistenza mano-oggetto & Fisica:** dare peso mirato alla traslazione relativa $t_{\text{obj}} - t_{\text{hand}}$ e, se utile, aggiungere una leggera loss di riproiezione 2D o penalità di interpenetrazione per tenere `PD < 2.42 mm`.
  4. **Inizializzazione / Residui da HaMeR:** opzionalmente usare il Transformer Decoder pre-addestrato di HaMeR come prior per la posa articolata della mano (`PAV`/`PAJ` già fortissimi!) mentre le nuove head raffinano la posa globale e l'oggetto.
- [ ] **3.3 Valutazione Finale (`Table 2`) & Error Analysis:**
  - Confrontare `HaMeR-pretrained`, `Baseline` e `Your model` su tutte le 10 metriche.
  - Analisi per sorgente di errore: mano vs. oggetto, traslazione globale vs. posa articolata (`MPJPE` vs `RRJ` vs `PAJ`), rotazione vs. traslazione sull'`ADD`, breakdown per oggetto YCB.
- [ ] **3.4 Risultati Qualitativi (`Fig. 4`):**
  - Rendering 3D delle mesh MANO (778 vertici) + mesh YCB orientata e traslata sovrapposte all'immagine RGB con trasparenza `alpha = 0.65` e colori distinti + proiezione 2D dei 21 joint, affiancando **Original RGB | Ground Truth | Prediction** (includendo sia casi di successo che failure cases: occlusioni severe, errori di profondità, interpenetrazioni).

---

### FASE 4 — Estensione Avanzata: Contact Pose Estimation (`ContactNet`)

**Perché questa estensione:**
- È la più **semplice e veloce** da implementare e addestrare su RTX 3070 8 GB (backbone HOI + pose head completamente **congelati**; si allena solo una piccola testa MLP).
- Riutilizza direttamente le distanze 3D mano-oggetto già calcolate in Fase 1!

**Step operativi:**
- [ ] **4.1 Ground Truth Contact Maps:** per ogni frame con contatto attivo, etichettare ciascuno dei 778 vertici MANO come `1` se la distanza punto-superficie dalla mesh YCB trasformata è $\le 5$ mm, `0` altrimenti. Documentare nel report tutti i parametri scelti (soglia in mm, numero di vertici/facce della mesh, percentuale media di vertici in contatto — tipicamente ~5–15%, forte sbilanciamento di classe!).
- [ ] **4.2 Architettura `ContactNet` (`models/contact_net.py`):**
  - Congelare tutto il modello HOI addestrato in Fase 3.
  - Collegare alle feature latenti condivise una MLP head leggera (es. `Linear -> LayerNorm -> GELU -> Dropout -> Linear -> 778 logits`; opzionalmente concatenando `obj_category_embedding` e la posa relativa predetta per migliorare F1/IoU!).
- [ ] **4.3 Training & Gestione Class Imbalance (Ref. [8]):**
  - Baseline con `BCEWithLogitsLoss()`.
  - Miglioramento ispirato a Ref. [8]: confronto con `BCEWithLogitsLoss(pos_weight=...)` e/o `Focal Loss + Dice Loss` + tuning della soglia di classificazione $\tau$ su Validation per massimizzare `F1-Score` e `IoU`.
- [ ] **4.4 Risultati (`Table 3`), Diagramma & Visualizzazioni (`Fig. 5`):**
  - Compilare **Tabella 3** (`Precision`, `Recall`, `F1-Score`, `IoU`).
  - Disegnare il diagramma completo dell'architettura (`ViT-H frozen -> Shared Features -> Frozen Pose Heads + Trainable Contact MLP -> 778 Contact Probs`).
  - Generare visualizzazioni 3D (stile Fig. 5) che evidenziano i vertici in contatto predetti vs. GT sulla mesh della mano e dell'oggetto.

---

### FASE 5 — Riproducibilità, Pulizia Codice & Report Finale

- [ ] **5.1 Verifica end-to-end:** testare su ambiente pulito che `requirements.txt`, `scripts/prepare_splits.py`, `train.py` e `eval.py` riproducano senza errori tutte le tabelle e le figure.
- [ ] **5.2 Stesura Report Finale (inglese, LaTeX consigliato):**
  1. *Introduction & Literature Review* (Tassonomia HOI Pose vs Reconstruction, Rappresentazioni parametriche vs non-parametriche/implicite, Metriche, Loss).
  2. *Dataset & Preprocessing* (DexYCB 10%, Active Object 2–5 mm, Split 80/10/10 per video, Augmentation, Fig. 2).
  3. *HaMeR Benchmark on DexYCB* (Setup, Tabella 1, Discussione pretrained vs trained).
  4. *HOI Pose Estimation Model* (Diagramma architetturale, Loss multi-task, Ablation, Tabella 2 vs Baseline, Error analysis, Visualizzazioni qualitative Fig. 4).
  5. *Extension: Contact Pose Estimation* (Parametri contact map, Diagramma `ContactNet`, Gestione sbilanciamento, Tabella 3, Visualizzazioni Fig. 5).
  6. *Conclusions & Limitations*.

---

## 5. Divisione Consigliata del Lavoro (Team di 4 Persone)

| Ruolo | Responsabile | Focus Principale | Deliverable Chiave |
| :--- | :--- | :--- | :--- |
| **1. Data & Geometry Lead** | Membro 1 | Dataset DexYCB, `calibration`/`models`/`MANO`, `DexYCBHOIDataset`, Active Object & Contact GT, Split 80/10/10, Rendering 3D | `data/`, `utils/mano_utils.py`, `utils/visualization.py`, `configs/splits/`, Fig. 2 & Fig. 4 |
| **2. HaMeR & Metrics Lead** | Membro 2 | Setup `HaMeR`, eval `HaMeR-pretrained`, training `HaMeR` (Parte 2), suite di tutte le 10 metriche + test | `models/hamer_wrapper.py`, `utils/metrics.py`, `utils/geometry.py`, `eval.py`, Tabella 1 |
| **3. HOI Modeling Lead** | Membro 3 | Architettura `HOINet`, loss multi-task, bbox/camera conditioning, training loop + W&B, ablation per battere Baseline | `models/hoi_net.py`, `models/losses.py`, `train.py`, Tabella 2 & Error Analysis |
| **4. Extension & Report Lead** | Membro 4 | Literature review, `ContactNet` (Parte 4, gestione class imbalance, tuning soglia), diagrammi architetturali, coordinamento Report | `models/contact_net.py`, Tabella 3, Fig. 5, Literature Review & Report LaTeX |

### Regole Git per il Team (Lab 3)
1. **Branching:** `main` sempre stabile; ognuno lavora su branch dedicati (`feat/data-pipeline`, `feat/hamer-eval`, `feat/hoi-model`, `feat/contact-net`) e apre Pull Request prima del merge.
2. **Commit piccoli e parlanti** (es. `feat(metrics): add PA-MPJPE and ADD unit tests`).
3. **Zero file pesanti su Git:** prima di `git push`, verificare sempre con `git status` che nessun `.tar.gz`, `.pth`, immagine o file in `dataset/` sia in staging.
4. **W&B obbligatorio per ogni training:** loggare `config` completa, `git commit hash`, curve `train/val` e metriche di validazione ad ogni epoca.

---

## 6. Prossimi Passi Immediati (Resto della Fase 0)

1. Fare `git push` dello scheletro appena creato su `dev` così tutto il team ha la stessa base pulita.
2. Verificare con la TA / PoliTO se avete accesso al Cluster HPC (domanda #5 in `Docs/TA_QUESTIONS.md`); in ogni caso il codice è già pronto sia per `--profile cluster_hpc` sia per `--profile local_3070` / `colab_t4`.
3. Creare il virtual environment Python 3.10 + PyTorch CUDA sull'ambiente scelto e verificare con `python scripts/check_env.py`.
4. Scaricare `calibration/`, `models/` da DexYCB, registrarsi su `mano.is.tue.mpg.de` per `MANO_RIGHT.pkl`/`MANO_LEFT.pkl`, e scaricare i pesi di HaMeR.
5. Portare `Docs/TA_QUESTIONS.md` al prossimo ricevimento (Mercoledì 17:00–18:00) o su Discord.
