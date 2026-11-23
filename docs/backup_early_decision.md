# Backup task: confidence-based early decision

Instead of always predicting at a fixed share of the clip, the system decides per clip when it has
seen enough:

    at each step (10%, 20%, ... of the clip observed):  C >= tau  -> predict now
                                                        C <  tau  -> wait for 10% more
    at 100% it must predict

Reproduce with `python -m src.decision.early_decision` (about 10 s; no training, it replays the
Task 5 models' saved scores). Tables: `results/tables/backup_decision_*.csv`; figure:
`results/figures/backup_early_decision.png`.

## Setup

- **Models:** the Task 5 ("csval") models, already scored at every 10% step on the 4 validation
  performers (1,573 clips) and the test set (3,296 clips). Predictors: each single model, pose +
  R(2+1)D, and the fusion of all three (geometric mean, the best fusion in Task 5).
- **Confidence C** (none of them is told how much of the clip has been seen):
  - `max_prob`: the highest class probability
  - `margin`: highest minus second-highest probability
  - `entropy`: 1 - normalised entropy
  - `stable`: max_prob, counted only once the top-1 class is unchanged from the previous step
  - `learned`: logistic regression estimating P(the current prediction is correct) from the
    signals above, the change in max_prob since the last step and how many models agree
    (12 inputs for the fusion of three)
- **Protocol (as in Task 5):** the learned confidence and every threshold tau are chosen on the
  validation performers only, and the test set is used once. The learned confidence is fitted
  leave-one-performer-out for choosing tau.
- **Two kinds of target**, each also applied to the fixed-share baseline, chosen the same way on
  validation:
  - *accuracy target*: lose at most 1 / 2 / 5 points of full-clip accuracy, as early as possible
  - *earliness budget*: observe at most 30 / 40 / 50% on average, as accurately as possible
- **Measures:** test accuracy; the mean share of the clip observed when deciding; 95% bootstrap
  intervals of the paired difference from the fixed rule, resampling test clips.
- **Oracle:** decides at the first step where the prediction is right. It is a bound only; no real
  rule can know this.

## 1. Results

Fusion of all three models, `max_prob` confidence (`backup_decision_points.csv`):

| Target (chosen on validation) | tau | Test accuracy | Mean observed | Fixed rule: share, accuracy | Accuracy diff [95% CI] | Observed diff [95% CI] |
|---|---|---|---|---|---|---|
| within 1 pt of full clip | 0.945 | 93.6 | 46.0% | 60%, 92.5 | +1.2 [+0.4, +1.9] | **-14.0 [-14.7, -13.2]** |
| within 2 pt of full clip | 0.916 | 92.6 | 42.7% | 60%, 92.5 | +0.1 [-0.7, +0.8] | **-17.3 [-18.0, -16.6]** |
| within 5 pt of full clip | 0.826 | 90.6 | 36.7% | 50%, 89.7 | +0.8 [-0.1, +1.8] | **-13.3 [-14.0, -12.7]** |
| observe <= 30% on average | 0.754 | 87.4 | 33.1% | 30%, 77.1 | **+10.3 [+9.0, +11.7]** | +3.1 [+2.5, +3.6] |
| observe <= 40% on average | 0.916 | 92.6 | 42.7% | 40%, 84.2 | **+8.4 [+7.3, +9.4]** | +2.7 [+2.0, +3.5] |
| observe <= 50% on average | 0.969 | 94.3 | 49.6% | 50%, 89.7 | **+4.6 [+3.7, +5.5]** | -0.4 [-1.2, +0.5] |

Full-clip accuracy of the fusion is 94.9%.

- **Deciding per clip beats a fixed share by a wide margin.** For the same accuracy as predicting
  at 60% of every clip (92.5%), the confidence rule needs on average only 42.7% of the clip:
  **17 points less observation**. For about the same average observation as a fixed 30-40%, it is
  **8-10 points more accurate**.
- **Why it works:** some clips are clear early and others are not. With tau = 0.916, 80.5% of
  clips are decided by the halfway point, while the hard ones wait for more frames. The left panel
  of the figure shows the confidence curves above the fixed-share curve over the whole 15-60%
  range.
- **On test the budgets are slightly overshot** (33.1% observed for a 30% budget, 42.7% for 40%).
  The validation performers are easier than the test performers, the same gap as in Task 5, so
  the models are less often confident on test and wait longer. The accuracy gain is much larger
  than what those 3 extra points of observation buy with a fixed rule (about +2 points between
  30% and 33%).
- **The oracle** (97.6% at 24% observed) shows there is still room: no real confidence measure
  knows exactly when a prediction has become right.

## 2. Which confidence measure?

Fusion of all three, test accuracy at mean observed (difference from the fixed rule):

| Confidence | Within 2 pt of full clip | Budget 30% | Budget 40% |
|---|---|---|---|
| max_prob | 92.6 at 42.7% | 87.4 at 33.1% (+10.3) | 92.6 at 42.7% (+8.4) |
| margin | 92.4 at 42.0% | 86.7 at 32.6% (+9.6) | 92.4 at 42.0% (+8.2) |
| entropy | 92.5 at 42.6% | 87.3 at 33.6% (+10.3) | 92.5 at 42.6% (+8.3) |
| stable | 92.3 at 42.5% | 82.0 at 31.9% (+4.9) | 92.3 at 42.4% (+8.1) |
| learned (12 inputs) | 92.8 at 43.0% | 87.4 at 33.3% (+10.4) | 92.6 at 42.8% (+8.4) |

- **The plain maximum probability is as good as anything.** The learned confidence adds at most
  0.1-0.2 points, within noise. This is the same lesson as Task 5: the models' own probabilities
  already carry the information, and little is gained by learning on 1,573 validation clips.
- **Requiring a stable prediction hurts under tight budgets** (+4.9 vs +10.3 at 30%). It can never
  decide at 10%, and waiting for the top-1 class to repeat costs a step on clips that were
  already clear.

## 3. Fusion makes earlier decisions possible

`max_prob` rule, target "within 2 points of full clip", per predictor:

| Predictor | Test accuracy | Mean observed | Decided by 50% | Fixed rule (same target) |
|---|---|---|---|---|
| CTR-GCN (pose) | 90.1 | 51.7% | 65.3% of clips | 70%, 90.7 |
| R(2+1)D | 87.7 | 44.7% | 74.0% | 60%, 89.1 |
| V-JEPA 2 | 88.1 | 46.7% | 73.2% | 60%, 87.5 |
| Pose + R(2+1)D | 91.6 | 41.2% | 81.3% | 60%, 92.5 |
| Fusion of all three | 92.6 | 42.7% | 80.5% | 60%, 92.5 |

- Every model gains from deciding per clip. The fused predictors decide earliest **and** most
  accurately: they are more confident early, and their confidence is more trustworthy (middle
  panel of the figure).
- Pose + R(2+1)D is again the practical choice: almost the same as all three, at 15x less compute.

## 4. When it decides, by action

Fusion of all three, tau = 0.916 (`backup_decision_per_action.csv`):

| Action | Mean observed when deciding | Accuracy (full clip) |
|---|---|---|
| stand up | 23% | 99.6 (99.6) |
| brush hair | 33% | 97.4 (98.9) |
| sit down | 37% | 95.6 (98.5) |
| jump up | 38% | 99.6 (100.0) |
| drink water | 39% | 90.1 (92.0) |
| staggering | 41% | 99.6 (100.0) |
| kicking something | 47% | 92.4 (96.7) |
| sneeze/cough | 47% | 85.9 (91.3) |
| falling down | 49% | 91.6 (99.3) |
| brush teeth | 50% | 87.5 (89.0) |
| headache | 50% | 92.0 (92.0) |
| eat meal | 59% | 79.3 (81.1) |

- The system waits longest on actions that look alike early (eat meal, brush teeth, headache,
  sneeze/cough: hand-to-head movements) and decides fastest on distinctive whole-body motion
  (stand up, sit down, jump up).
- **Falling down costs the most accuracy** (91.6 vs 99.3 on the full clip). Its start looks like
  staggering or sitting down, and the models are sometimes confidently wrong there. For a
  safety-relevant action, a per-action (lower-risk) threshold would be the next thing to try.

## 5. Cost

- Deciding needs no training (max_prob) or a 12-weight logistic regression (learned). Choosing tau
  and evaluating everything takes about 10 s.
- **In streaming use the models run at every check.** At the headline point the fusion checks
  4.3 times per clip on average (10%, 20%, ...), so it costs about 4.3 forward passes instead of
  1. For pose + R(2+1)D that is about 4.1 x 85 = ~350 GFLOPs per clip, against 85 for a single
  prediction at a fixed share. The cost buys an earlier answer, not a cheaper one. Checking every
  20% instead of 10% would halve it, at the cost of coarser decisions (not tried).

## Limits

- Steps are 10% of each clip, as in Tasks 2-5. A real stream would check every fixed number of
  frames; for these clips that is similar, but untested.
- Each check re-runs the models on the whole prefix seen so far; no model state is carried over.
- The thresholds were chosen on 4 validation performers who are easier than the test performers,
  so on test the system observes 1-3 points more than targeted (section 1).
- One tau for all actions; per-action thresholds or a cost for wrong early answers were not tried.
