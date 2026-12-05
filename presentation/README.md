# PSF-Reconstruction Transformer — AO Team Seminar (Slidev)

This directory holds the 60-minute tutorial-style Slidev presentation and reproducible Python figure-generation pipeline for the **PSF-Reconstruction Transformer** (leaving `output/pdf/` untouched).

## Directory Layout

```text
presentation/
├── storyboard.md          # Locked 27-slide main + 6-slide backup blueprint & figure manifest
├── slides.md              # Slidev deck (generated from storyboard.md)
├── style.css              # Light editorial scientific theme matching output/pdf/ palette
├── package.json           # Slidev scripts (dev, build, export, export:clicks)
├── data/                  # Cached synthetic physical insets exported from ../SPECULA (main)
├── figures/               # Programmatically generated 300 DPI .png + vector .pdf figures
└── scripts/               # export_specula_insets.py & generate_figures.py
```

## Skill Stack

This presentation is designed for agentic generation using:
- Project-local skill: `../.agents/skills/psfr-presentation/SKILL.md`
- Global Stack B skills: `scientific-visualization`, `canvas-design`, and `slidev`

## Workflow

1. **Export SPECULA insets:** Run `presentation/scripts/export_specula_insets.py` against the sibling `../SPECULA` repository (`main` branch) to cache `presentation/data/specula_insets.npz`.
2. **Generate figures:** Run `presentation/scripts/generate_figures.py` to produce 300 DPI `.png` and vector `.pdf` figures in `presentation/figures/`, then run the Vision-QA audit on every PNG.
3. **Present / export Slidev deck:**
   ```bash
   cd presentation
   npm install
   npm run dev            # Live interactive presentation with progressive v-click reveals
   npm run export         # Clean final-state PDF
   npm run export:clicks  # Step-by-step PDF including click states
   ```
