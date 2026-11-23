# Early Human Action Recognition from Partial Visual Observations

Capstone project (MAI, Saint Louis University) investigating how early an action can be
recognized from RGB and pose-based models under partial observation and viewpoint changes.

## Status
| Task | Status |
|---|---|
| 1. Baseline RGB and pose pipelines on full clips | Done |
| 2. Early recognition from partial observations (10-100%) | Done |
| 3. RGB vs. pose comparison | Done |
| 4. Viewpoint robustness (seen views and an unseen 45° view) | Done, see docs/task4_findings.md |
| 5. RGB-pose fusion | Done, see docs/task5_findings.md |
| Backup: confidence-based early decision | Done, see docs/backup_early_decision.md |

## Structure
- `data/raw/`, `data/processed/` — downloaded and preprocessed data (gitignored, see Data)
- `data/metadata/` — the clip list of the 12-class benchmark
- `src/data_prep/` — clip list, RGB frame cache, V-JEPA 2 feature extraction
- `src/models/` — datasets and models for pose (CTR-GCN) and RGB (R(2+1)D, V-JEPA 2)
- `src/training/` — training scripts
- `src/evaluation/` — the shared evaluation harness and the results table
- `src/fusion/` — Task 5 RGB-pose fusion; `src/decision/` — backup task, confidence-based early decision
- `experiments/` — checkpoints and logs (gitignored)
- `results/tables/baseline_results.csv` — accuracy of every model at every observation ratio
- `tests/` — unit tests

## Data
NTU RGB+D 60 (ROSE Lab licence, not redistributed here): the skeletons of all 60 classes and
the RGB videos of 12 classes. Anyone re-running this repo must request and download the data
themselves. Skeletons are preprocessed with the CTR-GCN code (`external/CTR-GCN`, not included),
which also provides the pose model and its published NTU-60 checkpoint.

## The 12-class benchmark
All experiments use the 12 NTU-60 classes that have RGB videos on disk: drink water, eat meal,
brush teeth, brush hair, sit down, stand up, kicking something, jump up, sneeze/cough,
staggering, falling down and headache (A001-A004, A008, A009, A024, A027, A041-A044).
`data/metadata/ntu12_clips.csv` lists the 11,317 clips that have both a video and a usable
skeleton, split cross-subject into 8,021 train and 3,296 test clips, so every model trains and
tests on identical clips.

| Model | Input | Starting point |
|---|---|---|
| CTR-GCN (joint) | skeleton | published NTU-60 checkpoint |
| R(2+1)D-18 | RGB, fixed centre crop | Kinetics-400 weights, fine-tuned end to end |
| V-JEPA 2 ViT-L | RGB, fixed centre crop | encoder frozen, attentive probe trained |

The RGB models get the centred full-height square of each frame. They are not given a box
around the actor: such a box would come from the skeleton and make the comparison with pose
unfair.

## Partial observation
At observation ratio r a model sees only the first ceil(r x T) frames of a T-frame clip, for
r = 10%, 20%, ..., 100%. The ratio is relative to each clip's own length (32-225 frames, median
77, at 30 fps), so 10% is 4 frames of the shortest clip and 23 of the longest. The visible part
is resampled to the model's fixed input length (16 RGB frames, 64 skeleton frames).

Each model exists in two versions:
- **full-clip training**: trained on complete clips, then tested on cut ones. For pose this is
  the published 60-class checkpoint with its scores restricted to the 12 classes.
- **cut-clip training**: every training clip is cut to a random ratio, still starting at the
  first frame. Pose and R(2+1)D draw from all ten ratios; the V-JEPA 2 probe from 10, 20, 30,
  40, 50, 70 and 100%.

## Results
Top-1 accuracy (%) on the 3,296 test clips; chance is 8.3%. One run per model, final epoch.

| Observed | 10% | 20% | 30% | 40% | 50% | 60% | 70% | 80% | 90% | 100% |
|---|---|---|---|---|---|---|---|---|---|---|
| Pose, full-clip training | 12.0 | 14.3 | 28.9 | 50.9 | 73.0 | 86.4 | 90.6 | 92.6 | 93.1 | 93.4 |
| R(2+1)D, full-clip training | 12.7 | 16.1 | 24.5 | 38.5 | 55.4 | 77.2 | 85.9 | 90.9 | 93.0 | 93.5 |
| V-JEPA 2, full-clip training | 11.5 | 15.7 | 26.6 | 45.5 | 63.2 | 78.2 | 85.8 | 90.4 | 91.4 | 91.7 |
| Pose, cut-clip training | 31.5 | 50.2 | 68.3 | 78.3 | 84.4 | 88.3 | 90.2 | 91.2 | 91.2 | 90.7 |
| R(2+1)D, cut-clip training | 35.4 | 50.5 | 66.5 | 76.1 | 83.2 | 89.6 | 91.5 | 92.8 | 93.1 | 93.0 |
| V-JEPA 2, cut-clip training | 34.4 | 51.8 | 70.8 | 79.2 | 85.3 | 88.6 | 90.1 | 90.4 | 90.4 | 90.7 |

- Trained on full clips, all three models are near chance below 30% observed.
- Cut-clip training roughly triples accuracy at 10% and reaches 83-85% with half the clip, at
  a cost of 0.5-2.7 points on full clips.
- With cut-clip training neither RGB nor pose is ahead overall (within about 4 points at every
  ratio). Per action, pose is earlier on whole-body motion (falling down) and RGB on actions
  with a hand-held object (drink water, brush hair).

## Reproducing
```bash
python -m src.data_prep.build_ntu12_clips            # clip list
python -m src.data_prep.extract_rgb_frames           # frame cache for R(2+1)D
python -m src.data_prep.extract_vjepa_features       # frozen V-JEPA 2 tokens, full clips

# full-clip training
python -m src.training.train_rgb
python -m src.training.train_vjepa_probe

# cut-clip training
python -m src.training.train_pose
python -m src.training.train_rgb --cut
python -m src.data_prep.extract_vjepa_features --splits train --ratios 0.1 0.2 0.3 0.4 0.5 0.7
python -m src.training.train_vjepa_probe --cut-ratios 0.1 0.2 0.3 0.4 0.5 0.7 1.0

# evaluation at every ratio -> results/tables/baseline_results.csv
python -m src.data_prep.extract_vjepa_features --splits test --ratios 0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9
python -m src.evaluation.eval_ntu12 --model pose --task2    # also: r2plus1d, vjepa2, pose_cut, r2plus1d_cut, vjepa2_cut

# Task 4: unseen viewpoint (train on cameras 2+3, test on camera 1)
python -m src.training.pretrain_pose_ntu60                  # CTR-GCN on NTU-60 without camera 1
python -m src.training.train_pose --protocol cv
python -m src.training.train_rgb --cut --protocol cv --eval-every 5
python -m src.training.train_vjepa_probe --cut-ratios 0.1 0.2 0.3 0.4 0.5 0.7 1.0 --protocol cv
python -m src.evaluation.eval_ntu12 --model pose_cv --task2 # also: r2plus1d_cv, vjepa2_cv
python -m src.evaluation.task4_analysis

python -m unittest tests.test_evaluation tests.test_partial_observation
```
