# BRCR Neighbor Influence Model

This repository contains the reproducible implementation of the Neighbor Influence Model (NIM) for spatial transcriptomics analysis, using the publicly available BRCR (Breast Cancer) dataset.

> **Note:** The original MICCAI 2026 paper used the private MD Anderson Cholangiocarcinoma dataset, which cannot be released. This repository provides a complete re-implementation of the same pipeline using the public BRCR dataset.

## Dataset

- **BRCR (Breast Cancer) dataset**
- 8 cell types, ~30,000 cells, 536 genes
- Data location: `data/raw/MICCAI_BRCR.h5ad`

## Installation

```bash
pip install -r requirements.txt
```

## Usage

Run the complete pipeline:

```bash
python scripts/run_all.py
```

## Results

All results are saved in the `results/` folder:

```
results/
├── figures/          # All figures (PNG, PDF, SVG)
├── tables/           # All CSV tables
└── models/           # Trained model (.pt)
```