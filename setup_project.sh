#!/usr/bin/env bash
# Run this once inside your empty project root.
set -e

# --- Top-level folders ---
mkdir -p data/raw/nucla
mkdir -p data/raw/ntu60/nturgbd_raw/nturgb+d_skeletons
mkdir -p data/raw/ntu60/nturgbd_raw/nturgb+d_skeletons120
mkdir -p data/raw/ntu60/nturgbd_raw/rgb_subset
mkdir -p data/raw/ntu60/nturgbd_raw/missing_skeletons

mkdir -p data/processed/nucla/skeleton_npy
mkdir -p data/processed/nucla/splits
mkdir -p data/processed/ntu60/skeleton_npy
mkdir -p data/processed/ntu60/rgb_frames
mkdir -p data/processed/ntu60/splits

mkdir -p data/metadata

mkdir -p src/data_prep
mkdir -p src/models/rgb
mkdir -p src/models/pose
mkdir -p src/models/fusion
mkdir -p src/training
mkdir -p src/evaluation
mkdir -p src/utils

mkdir -p configs
mkdir -p notebooks
mkdir -p experiments/checkpoints
mkdir -p experiments/logs
mkdir -p results/figures
mkdir -p results/tables
mkdir -p docs/literature
mkdir -p tests

# --- Keep empty folders in git ---
find data src configs notebooks experiments results docs tests -type d -empty -exec touch {}/.gitkeep \;

# --- .gitignore ---
cat > .gitignore << 'EOF'
# Datasets (never commit raw or processed data — NTU license forbids redistribution)
data/raw/**
data/processed/**
!data/raw/**/.gitkeep
!data/processed/**/.gitkeep

# Experiment artifacts
experiments/checkpoints/**
experiments/logs/**
!experiments/checkpoints/.gitkeep
!experiments/logs/.gitkeep

# Python
__pycache__/
*.pyc
*.pyo
.ipynb_checkpoints/
venv/
.env
*.egg-info/

# OS / IDE
.DS_Store
.vscode/
.idea/
EOF

# --- README skeleton ---
cat > README.md << 'EOF'
# Early Human Action Recognition from Partial Visual Observations

Capstone project (MAI, Saint Louis University) investigating how early an action can be
recognized from RGB and pose-based models under partial observation and viewpoint changes.

## Structure
- `data/raw/` — untouched downloaded data (gitignored, see Data section below)
- `data/processed/` — cleaned skeleton/frame arrays + train/test split files
- `data/metadata/` — class lists, selected-subset definitions
- `src/` — all code: data prep, models (rgb/pose/fusion), training, evaluation
- `configs/` — experiment config files
- `notebooks/` — exploratory notebooks
- `experiments/` — checkpoints and logs (gitignored)
- `results/` — figures and tables for the report
- `docs/literature/` — notes on related papers

## Data
This project uses NTU RGB+D (skeleton, ROSE Lab license — not redistributed here) and
N-UCLA / NW-UCLA (skeleton, Dropbox mirror). See `docs/literature/dataset_notes.md` for
access instructions. Anyone re-running this repo must request/download the data themselves.

## Tasks
1. Baseline RGB + pose pipelines (full sequences)
2. Early recognition from partial observations (10–100% ratios)
3. RGB vs. pose comparison
4. Viewpoint robustness
5. RGB–pose fusion
6. (Backup) Confidence-based early decision
EOF

# --- placeholder metadata files ---
touch data/metadata/ntu60_action_classes.csv
touch data/metadata/ntu60_subset_selection.csv
touch data/metadata/nucla_action_classes.csv

echo "Project structure created."
