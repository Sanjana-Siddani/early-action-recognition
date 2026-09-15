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
