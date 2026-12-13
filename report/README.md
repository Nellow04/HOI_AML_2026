# HOI_AML_2026 — LaTeX Report (`report/`)

This folder contains the modular LaTeX source for our final project report, designed to compile cleanly out-of-the-box on **Overleaf** (or any standard TeX Live / MiKTeX installation) with zero custom `.cls` dependencies.

## Modular File Ownership (Zero Merge Conflicts)

| File | Owner | Status |
| :--- | :--- | :--- |
| `main.tex` | Shared (Title, Abstract, Packages) | Ready (fill surnames + Wave 3 abstract numbers) |
| `references.bib` | Shared (All 13 spec refs + supporting papers) | Ready |
| `sections/01_introduction.tex` | **Francesco** (Track 4) | **First full draft** (taxonomy, representations, metrics, losses, contact) |
| `sections/02_dataset.tex` | **Nello** (Track 1) | **Complete** (awaiting figure PNG upload from Drive) |
| `sections/03_hamer_benchmark.tex` | **Riccardo** (Track 2) | Scaffold + Val reference ready (awaiting Wave 3 Test) |
| `sections/04_hoi_model.tex` | **Alessio** (Track 3) | Scaffold + Table 2 Baseline pre-filled |
| `sections/05_contact_extension.tex` | **Francesco** (Track 4) | Method drafted (contact maps, architecture, losses, protocol); results pending |
| `diagrams/*.tex`, `tables/table3b_contact_ablation.tex` | **Francesco** (Track 4) | TikZ `ContactNet` / `HOINet` diagrams + Val ablation table |
| `sections/06_conclusions.tex` | **All Team** | Scaffold ready |

## How to Compile on Overleaf

1. Upload the entire `report/` folder to Overleaf (or link directly to this GitHub repository).
2. Set the main document to `main.tex` and compiler to **pdfLaTeX**.
3. Missing images inside `figures/` automatically render as clean placeholder boxes via `\maybeincludegraphics`, so the PDF always compiles without errors!
4. As figures are exported from Google Drive (`MyDrive/HOI_AML_2026/figures/`), copy them into `report/figures/` with the expected filenames:
   - `fig2_dataset_inspection.png` — Figure 2 RGB/Depth/2D-3D inspection panel (`scripts/inspect_dataset.py`)
   - `fig2_filtering_stats.png` — Filtering & contact vertex distribution plot (`scripts/inspect_dataset.py`)
   - `fig2_gt_mesh_verify.png` — Ground-truth MANO + YCB transparent overlay verification (`scripts/render_qualitative.py --mode gt-verify`)
   - `fig3_hoi_architecture.png` — `HOINet` architecture diagram (Track 3; a TikZ draft is available in `diagrams/hoinet.tex`)
   - `fig4_hoi_qualitative.png` — Predicted vs. GT HOI overlays (`scripts/render_qualitative.py --mode compare`)
   - `fig5_contact_maps.png` — 3D hand contact heatmap visualization (`scripts/visualize_contacts.py`)

## Local build

`make` (latexmk + pdflatex) or any engine on `main.tex`; build artifacts are git-ignored (`report/.gitignore`). The `ContactNet` architecture figure is TikZ (`diagrams/contactnet.tex`), so no PNG is needed.
