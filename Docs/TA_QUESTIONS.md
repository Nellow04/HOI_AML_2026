# Questions for Teaching Assistant (Stephany Ortuño)

> **Nota per il team:** Tutte le domande già chiarite in `Docs/Q&A.txt` (soglia Active Object 2–5 mm tra mesh 3D, split 80/10/10 per video, augmentation solo su train, intrinsics dalla cartella `calibration/` del DexYCB originale) sono state **escluse** da questo elenco per non fare domande ridondanti.  
> Le domande qui sotto sono già scritte in **inglese** pronte da copiare/incollare su Discord o porre al ricevimento di mercoledì (17:00–18:00).

---

## 1. Dataset & Preprocessing (Part 1)

1. **Frames without active hand-object contact:**  
   Once we detect frames where the minimum 3D mesh-to-mesh distance between the hand and the target object exceeds the 2–5 mm threshold (no active contact), should we **discard/filter out** those frames completely from Train, Validation, and Test sets, or keep them with a "no-contact" flag? *(Clarifying this is important to keep our Table 2 evaluation consistent with your Baseline.)*

2. **Missing external DexYCB assets (`models/` and `MANO`):**  
   In addition to downloading `calibration/` from the original DexYCB release (for camera intrinsics, extrinsics, and subject MANO `betas`), should we also download `models/` (the 20 YCB 3D `.obj` meshes) from DexYCB and `MANO_RIGHT.pkl` / `MANO_LEFT.pkl` from `mano.is.tue.mpg.de`?

3. **Left-hand vs. Right-hand sequences:**  
   Since `20200709-subject-01` contains both right-hand and left-hand captures, while HaMeR operates in a canonical right-hand space (horizontal image flip for left hands), is flipping left-hand crops horizontally (and un-flipping 3D predictions for evaluation) the recommended way to handle left hands in Parts 2 and 3?

---

## 2. HaMeR Benchmark & Compute Constraints (Part 2 — Table 1)

4. **"Training HaMeR using DexYCB" (Table 1, Row 2):**  
   Does the second experiment (`HaMeR`) in Table 1 mean **fine-tuning** the pretrained HaMeR checkpoint on our 80% DexYCB training split, or **training from scratch** (random initialization / ImageNet ViT initialization)?

5. **GPU VRAM constraints (RTX 3070 — 8 GB VRAM) & PoliTO Cluster:**  
   - Will students have access to a PoliTO GPU cluster for this project, or should we rely on personal GPUs / Google Colab / Kaggle?
   - Since HaMeR's `ViT-H` backbone (~630M parameters) cannot be fine-tuned end-to-end on an 8 GB GPU, in Part 2 is it acceptable to freeze the `ViT-H` backbone (or apply LoRA / partial unfreezing) and train only the Transformer Decoder Head on DexYCB?

6. **Camera translation mapping for `HaMeR-pretrained`:**  
   Pretrained HaMeR outputs weak-perspective crop camera translation $\pi$ assuming a default focal length (5000 px). To evaluate global 3D errors (`MPVPE`, `MPJPE`, `RRV`, `RRJ`) on DexYCB, should we convert HaMeR's crop translation back to full-image camera space using DexYCB's real camera intrinsics $K$?

---

## 3. HOI Pose Estimation Model & Baseline Metrics (Part 3 — Table 2)

7. **Exact metric definitions to ensure fair comparison with the Baseline (Table 2):**
   - **`AUCV` & `AUCJ` (0–50 mm):** Given the baseline values (`0.17` and `0.11`), are these computed on **unaligned** global errors (`MPVPE` / `MPJPE`), root-relative errors (`RRV` / `RRJ`), or Procrustes-aligned errors (`PAV` / `PAJ`)?
   - **`PAV` baseline value:** Tables 2 & 4 list baseline `PAV = 8.80 mm`, whereas the text on page 6 mentions `baseline PAV = 9.93 mm`. Which value is the official reference target?
   - **`RRV` alignment:** Is root-relative vertex error (`RRV`) computed by subtracting the **wrist joint** (joint 0) or the mean of the 778 mesh vertices?
   - **`ADD` metric:** Is standard `ADD` used for all 20 YCB objects, or `ADD-S` for symmetric objects?
   - **`PD` (Penetration Depth, baseline `2.42 mm`):** Is `PD` computed as the **maximum** interpenetration depth per frame (averaged across test frames, 0 when non-penetrating) or the **mean** depth across penetrating vertices?

8. **Architecture flexibility (Text vs. Figure 3 & improving over Baseline):**  
   Page 3 describes aggregating frozen ViT spatial feature maps via *adaptive average pooling + shared projection layer*, while Figure 3 shows a *Transformer Head* feeding the 3 heads. Are we free to choose either design — and also add crop bounding-box / camera-intrinsics conditioning (or improved rotation/contact losses) to beat the baseline metrics?

9. **Object category input at inference time:**  
   Just to confirm: since the Object Head concatenates the shared latent features with an *object category embedding*, is the active object's ground-truth YCB class ID assumed to be known as input during evaluation?

---

## 4. Extension (Contact Pose Estimation) & Final Deliverables

10. **Contact Pose Estimation (`ContactNet`):**  
    - Is `5 mm` Euclidean point-to-surface distance the expected threshold to generate binary ground-truth contact labels across the 778 MANO vertices?
    - Given the strong class imbalance (only a small percentage of hand vertices are in contact), is it encouraged to compare vanilla BCE against imbalance-aware losses from Ref. [8] (e.g., weighted BCE, Focal Loss, or Dice Loss)?

11. **Final Report & Code format:**  
    - Is there a required LaTeX template or page limit for the final report?
    - For code delivery, is a clean modular PyTorch repository following Lab 3's structure (`data/`, `models/`, `utils/`, `train.py`, `eval.py`, `requirements.txt`) plus inspection/demo notebooks preferred?
