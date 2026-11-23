# Task 5: RGB-pose fusion for early action recognition

Setting: the 12-class NTU benchmark, cut-clip-trained models as in Tasks 2-4, 3,296 cross-subject
test clips. "Early" means the average over 10-50% of the clip observed. Reproduce with the
commands at the end; tables are in `results/tables/task5_*.csv` and the figure is
`results/figures/task5_fusion.png`. Model sizes, run times and compute: `docs/compute_log.md`.

## Protocol: a validation set no model has seen

Fusion has to be fitted on clips the models did not train on: on its own training clips a model
is overconfident, and a fusion fitted there learns to trust the wrong model. So 4 of the 20
cross-subject training performers (1, 18, 27, 28: 1,573 clips, ~131 per action, all three
cameras) were held out as a validation set, and all three models were retrained on the other
6,448 clips ("csval" protocol). That includes re-pretraining CTR-GCN on NTU-60 without these
performers: the published checkpoint had trained on them, and on their clips it scored 80.9% at
30% observed against 68.3% on test.

Every fusion method is fitted on the validation set only; its settings are chosen by
leave-one-performer-out cross-validation over the 4 validation performers; the test set is used
once. Learned heads are run with 5 seeds and averaged. **No fusion method is told the observation
ratio**: in real use the fraction of the action seen so far is unknown (the action's length is),
so fusion must work from the model outputs alone. (One reference method uses it; see below.)

The retrained models are within about 2 points of the Task 2-4 ones despite 20% less training data.

## Methods compared

Score level, on the frozen models' class probabilities:
- **average** and **geometric mean** (product of experts): no parameters
- **learned weights** (one per model), **temperature-calibrated average** (one temperature per model)
- **per-ratio weights**: one weight set per observation ratio; needs the ratio, so reference only
- **stacking**: logistic regression on the concatenated log-probabilities (444 parameters)

Feature level, on the vectors entering each model's final layer (F_Pose 256-d, F_R(2+1)D 512-d,
F_V-JEPA 2 1024-d), all with modality dropout:
- **feature MLP**: concatenate F_RGB and F_Pose, 2-layer MLP (0.23 M parameters)
- **gated fusion**: one small classifier per modality plus a gate that, per clip, outputs how much
  to trust each modality (0.13 M parameters)
- **score gate / confidence gate**: the gate mixes the frozen models' own predictions, so only the
  gate is learned (29 K / 835 parameters)

Cross-modal transfer (pose to RGB): the V-JEPA 2 probe retrained with a distillation loss towards
the pose model's predictions, either on every clip or **selectively** only where pose did better
than RGB on that clip (44.7% of training clip-ratio pairs).

## 1. Fusion vs single models

Test accuracy (%), `task5_summary.csv`; gain over the best single model (V-JEPA 2) with a 95%
bootstrap interval over test clips:

| Model | 10% | 30% | 50% | 100% | Early (10-50%) | Gain, early [95% CI] |
|---|---|---|---|---|---|---|
| Pose (CTR-GCN) | 31.8 | 69.2 | 85.3 | 91.4 | 63.1 | -0.3 [-1.3, +0.8] |
| R(2+1)D | 33.8 | 65.2 | 83.9 | 92.1 | 61.5 | -1.9 [-2.9, -0.9] |
| V-JEPA 2 | 34.1 | 68.7 | 84.4 | 89.8 | 63.3 | - |
| Pose + R(2+1)D, geometric mean | 36.5 | 75.1 | 89.0 | 94.9 | 68.0 | **+4.6 [+3.8, +5.5]** |
| Pose + V-JEPA 2, geometric mean | 36.9 | 75.4 | 88.0 | 93.4 | 68.2 | **+4.8 [+4.2, +5.5]** |
| All three, geometric mean | 38.2 | 77.1 | 89.7 | 94.9 | **69.8** | **+6.4 [+5.8, +7.1]** |
| All three, stacking (chosen on validation) | 38.5 | 76.5 | 89.3 | 94.4 | 69.1 | +5.7 [+4.9, +6.6] |

- **RGB-pose fusion beats every single model at every observation ratio.** Pose + one RGB model
  gains 4.6-4.8 points early; adding the second RGB model brings it to 6.4.
- **The gain is largest at 20-30% observed.** Against the best single model at each ratio, all
  three fused gain +7.6 points at 20% and +7.8 at 30%, against +4.1 at 10% (where every model is
  close to guessing) and +2.8 on full clips. Fusion helps most in exactly the early range the
  task is about.
- Both RGB models gain about the same from pose (+4.6 vs +4.8 early), although on their own they
  differ. Pose + R(2+1)D needs 15x less compute than pose + V-JEPA 2 (~85 vs ~1,248 GFLOPs per
  clip) for the same accuracy, which makes it the practical pair.

## 2. Which fusion method?

Every method against plain averaging of the same three models, early accuracy on test
(`task5_paired.csv`):

| Method | Learned parameters | Difference vs average [95% CI] |
|---|---|---|
| Geometric mean | 0 | +0.3 [+0.0, +0.6] |
| Temperature-calibrated average | 3 | +0.2 [+0.0, +0.5] |
| Learned weights | 2 | 0.0 [-0.2, +0.3] |
| Confidence gate | 835 | -0.2 [-0.5, +0.1] |
| Stacking | 444 | -0.3 [-1.1, +0.4] |
| Per-ratio weights (told the ratio) | 20 | -0.4 [-0.7, -0.1] |
| Gated fusion (features) | 0.13 M | -0.5 [-1.2, +0.2] |
| Score gate (features + confidence) | 29 K | -0.7 [-1.2, -0.2] |
| Feature MLP | 0.23 M | -1.1 [-1.8, -0.3] |

- **Simple score fusion is as good as anything learned, and the more a method learns, the worse
  it does.** The geometric mean is best (+0.3 over averaging); learned feature-level fusion is
  0.5-1.1 points below averaging. The same order holds for both two-model pairs.
- The reason: learned heads are fitted on 1,573 validation clips, whereas averaging reuses each
  model's own classifier, trained on 6,448. Cross-validation repeatedly chose the smallest,
  shortest-trained heads on offer, a sign of overfitting. Fusion heads trained on the models'
  training clips instead would see overconfident features (Protocol above).
- **Validation did not pick the test winner.** By cross-validation on the validation performers,
  stacking was best for every model combination (74.1% early for all three), but on test it is
  0.7 points below the geometric mean. The 4 validation performers are easier than the test
  performers (every model scores 1-6 points higher on them), and the methods fitted to them
  transfer less well. Under a strict protocol the reported fusion is stacking, 69.1% (+5.7); the
  geometric mean needs no fitting or choosing, so it is the better default.
- Knowing the observation ratio does not help either: per-ratio weights are slightly *worse*
  than one weight set (-0.4).

## 3. What the gate learned

The gated head (all three models) gives each model a weight per clip. It is not told the action
or the ratio, but averaged per action over 10-50% observed (figure, right panel):

| Action | Pose weight |
|---|---|
| sneeze/cough | 0.46 |
| falling down, staggering, jump up | 0.42 |
| ... | |
| brush hair, drink water | 0.31-0.33 |
| stand up | 0.30 |

It trusts pose most on whole-body motion and least on actions with a hand-held object, the
pattern found in Task 3 (pose earlier on falling down, RGB earlier on drink water and brush hair).
So the gate recovers when each modality is more reliable, but the weights stay close to equal
(0.30-0.46), which is why gating does not beat averaging.

## 4. Transferring pose knowledge into RGB (distillation)

The V-JEPA 2 probe as student, the pose model as teacher; loss weight chosen on validation
(alpha = 0.5 for both versions; 1 and 2 were worse):

| RGB model (test, %) | 10% | 30% | 100% | Early | Early, fused with pose (geometric) |
|---|---|---|---|---|---|
| V-JEPA 2, no distillation | 34.1 | 68.7 | 89.8 | 63.3 | **68.2** |
| Distilled on every clip | 32.3 | 69.6 | 90.6 | 63.3 | 67.4 |
| Distilled only where pose was better | 32.2 | 69.8 | 90.2 | 63.3 | 67.5 |

- **On its own the distilled RGB model is no better early** (63.3 either way): it gains about a
  point at 30-100% observed and loses two at 10%.
- **In fusion distillation hurts** (-0.7 to -0.8 points): after learning to copy pose, the RGB
  model makes more of the same mistakes as pose, and fusion profits from models that are wrong
  on different clips. Selective distillation hurts slightly less than copying everywhere, as
  intended, but still less than leaving RGB independent.
- Transfer would be useful when no skeleton is available at test time; for fusion, keeping the
  modalities independent is better.

## Answer to the Task 5 question

- **RGB-only vs pose-only vs fusion:** alone, pose and the two RGB models are within 2 points
  of each other early (61.5-63.3). Fusing pose with either RGB model adds 4.6-4.8 points early;
  fusing all three adds 6.4 (69.8% early, 77.1% at 30% observed vs 69.2% for the best single model).
- **When only a small part is observed:** the gain is largest at 20-30% observed (+7.6 to +7.8
  points over the best single model) and smaller at 10% (+4.1), where no model has enough to go
  on, and on full clips (+2.8).
- **How to fuse:** a lightweight fusion is enough: the geometric mean of the models' class
  probabilities, with no learned parameters, beats every learned fusion head tested. Learned
  gating does find the expected modality preferences, but gains no accuracy from them on this
  amount of data.

## Limits

- One training run per model, as in Tasks 2-4; the fusion heads are averaged over 5 seeds.
- The validation set is 4 performers; they turned out easier than the test performers, which
  limits how well validation can choose between fusion methods (section 2).
- Learned fusion was fitted on validation clips only. Training it on more clips (e.g. features
  from cross-fitted models) might change its standing against simple fusion; not tried.
- Distillation was tried only with the V-JEPA 2 probe as student (each R(2+1)D run takes ~3 h).
- The teacher's outputs on its own training clips are overconfident (87.8% at 30% observed vs
  67.6% on validation); temperature 4 softens them, but a cross-fitted teacher would be cleaner.

## Reproducing

```bash
./experiments/run_task5.sh          # csval split: retrain the three models, score val + test (~17 h)
python -m src.evaluation.eval_ntu12 --model pose_csval   --split train --ratios 0.1 0.2 0.3 0.4 0.5 0.7 1.0
python -m src.evaluation.eval_ntu12 --model vjepa2_csval --split train --ratios 0.1 0.2 0.3 0.4 0.5 0.7 1.0
./experiments/run_task5_distill.sh  # pose -> RGB distillation sweep (~1 h)
python -m src.fusion.run_fusion --students vjepa2_kd=vjepa2_kd_a0.5_csval vjepa2_skd=vjepa2_skd_a0.5_csval \
    --combos pose+vjepa2 pose+r2plus1d pose+r2plus1d+vjepa2 pose+vjepa2_kd pose+vjepa2_skd
python -m src.fusion.task5_analysis
```
