# Open Questions for Teaching Assistant (Stephany Ortuño)

> **Team note:** All questions already answered in `Docs/Q&A.txt` have been **removed** from this list:
> - Active Object detection (3D mesh-to-mesh distance, 2–5 mm threshold)
> - Compute resources (no PoliTO server access; Google Colab recommended)
> - 80/10/10 split by video/scene, taking into account pretrained HaMeR's unseen `s0` trials (ok if not all 20 objects appear in Test)
> - Off-screen hand filter (`>= 1` 2D joint inside `640×480`) + extra data augmentations on Train split
> - Camera intrinsics from the original DexYCB `calibration/` folder
>
> The remaining questions below are ready to copy-paste on Discord or ask during the Wednesday TA meeting (17:00–18:00).

---

## 1. Dataset & Preprocessing (Part 1)

1. **Handling frames without active hand-object contact:**  
   Once we identify frames where the minimum 3D mesh-to-mesh distance between the hand and the target object exceeds the 2–5 mm threshold (no active contact), should we **exclude/drop** those frames completely from Train, Validation, and Test sets, or keep them with a "no-contact" flag? *(Clarifying this ensures our Table 2 evaluation is consistent with the Baseline.)*

2. **Additional DexYCB & MANO assets (`models/` and `MANO_*.pkl`):**  
   Besides `calibration/` from the original DexYCB release (intrinsics, extrinsics, and Subject 01 MANO `betas`), should we also download `models/` (the 20 YCB 3D `.obj` meshes) from DexYCB and `MANO_RIGHT.pkl` / `MANO_LEFT.pkl` from `mano.is.tue.mpg.de`?

3. **Left-hand vs. Right-hand sequences:**  
   Since `20200709-subject-01` contains both right-hand and left-hand captures, while HaMeR operates in a canonical right-hand space (horizontal image flip for left hands), is flipping left-hand crops horizontally (and un-flipping 3D predictions for evaluation) the recommended way to handle left hands in Parts 2 and 3?

---

## 2. HaMeR Benchmark on Colab (Part 2 — Table 1)

4. **"Training HaMeR using DexYCB" (Table 1, Row 2):**  
   Does the second experiment (`HaMeR`) in Table 1 mean **fine-tuning** the pretrained HaMeR checkpoint on our 80% DexYCB training split, or **training from scratch** (random / ImageNet ViT initialization)?

5. **Fine-tuning scope on Google Colab T4 (16 GB VRAM):**  
   Since HaMeR's `ViT-H` backbone has ~630M parameters and full end-to-end FP32 training exceeds a Colab T4's 16 GB VRAM, is it acceptable in Part 2 to train with `fp16` mixed precision + gradient checkpointing, or freeze the `ViT-H` backbone (or use LoRA / partial unfreezing) and fine-tune the Transformer Decoder Head?

6. **Camera translation mapping for `HaMeR-pretrained`:**  
   Pretrained HaMeR outputs weak-perspective crop camera translation $\pi$ assuming a default focal length (5000 px). To compute global 3D errors (`MPVPE`, `MPJPE`, `RRV`, `RRJ`) on DexYCB, should we map HaMeR's crop translation back to full-image camera space using DexYCB's real intrinsics $K$?

---

## 3. HOI Pose Estimation Model & Baseline Metrics (Part 3 — Table 2)

7. **Exact metric definitions for apples-to-apples comparison with Baseline (Table 2):**
   - **`AUCV` & `AUCJ` (0–50 mm):** Given the baseline values (`0.17` and `0.11`), are these computed on **unaligned** global errors (`MPVPE` / `MPJPE`), root-relative errors (`RRV` / `RRJ`), or Procrustes-aligned errors (`PAV` / `PAJ`)?
   - **`PAV` baseline value:** Tables 2 & 4 list baseline `PAV = 8.80 mm`, whereas the text on page 6 mentions `baseline PAV = 9.93 mm`. Which value is the official reference target?
   - **`RRV` alignment:** Is root-relative vertex error (`RRV`) computed by subtracting the **wrist joint** (joint 0) or the mean of the 778 mesh vertices?
   - **`ADD` metric:** Is standard `ADD` used for all 20 YCB objects, or `ADD-S` for symmetric objects?
   - **`PD` (Penetration Depth, baseline `2.42 mm`):** Is `PD` computed as the **maximum** interpenetration depth per frame (averaged over test frames, 0 if non-penetrating) or the **mean** depth across penetrating vertices?

8. **Architecture flexibility (Text vs. Figure 3 & beating the Baseline):**  
   Page 3 describes pooling frozen ViT spatial feature maps via *adaptive average pooling + shared projection layer*, while Figure 3 shows a *Transformer Head* feeding the 3 heads. Are we free to choose either design — and also add crop bbox / camera-intrinsics conditioning or improved rotation/contact losses to outperform the baseline?

9. **Object category input at inference time:**  
   Since the Object Head concatenates the shared latent features with an *object category embedding*, can we confirm that the active object's ground-truth YCB class ID is assumed known as input during evaluation?

---

## 4. Extension (`ContactNet`) & Final Deliverables

10. **Contact Pose Estimation (`ContactNet`):**  
    - Is `5 mm` Euclidean point-to-surface distance the expected threshold for binary ground-truth contact labels across the 778 MANO vertices?
    - Given the strong class imbalance (only a small fraction of vertices are in contact), is it encouraged to compare vanilla BCE against imbalance-aware losses from Ref. [8] (e.g., weighted BCE, Focal Loss, or Dice Loss)?

11. **Final Report & Code format:**  
    - Is there a required LaTeX template or page limit for the final report?
    - For code submission, is a modular GitHub repository following Lab 3 (`data/`, `models/`, `utils/`, `train.py`, `eval.py`, `requirements.txt`) plus a Colab runner notebook preferred?
