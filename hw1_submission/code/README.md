# Colorizing the Prokudin-Gorskii Photo Collection
Ramya Amancherla | COMS 4732 Computer Vision II | Spring 2026

## Setup

Install dependencies:
```bash
pip install -r requirements.txt
```

## Directory Structure

Place input data alongside the code:
```
code/
├── align.py
├── requirements.txt
├── README.md
├── coms4732_hw1_data/          (provided data.zip contents)
└── external_data/               (3 custom images listed below)
```

## Running
```bash
python align.py
```

Results saved to `outputs/` directory with offsets in `offsets.txt`.

## Algorithm

**Single-Scale (JPG):** Exhaustive search over [-20, 20] pixels using L2/MSE metric. Blue channel is reference, Green and Red are aligned to it.

**Pyramid (TIF):** Coarse-to-fine alignment. Builds pyramid by 2x downsampling. Searches [-20, 20] at coarsest level, [-5, 5] at finer levels. Scales displacement by 2x between levels.

## Custom Images

From the Library of Congress Prokudin-Gorskii collection:
- brick_arcade.tif
- etrusskila.tif
- mosque_ruins.tif

https://www.loc.gov/collections/prokudin-gorskii/
