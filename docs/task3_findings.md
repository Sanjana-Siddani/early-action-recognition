# Task 3: RGB vs pose for early recognition

Setting: the 12-class NTU benchmark, cross-subject, 3,296 test clips (about 275 per action).
All three models were trained on randomly cut clips and are compared on identical test clips.
"Early" means the average over 10-50% of the clip observed. Reproduce with
`python -m src.evaluation.task3_analysis`; tables are in `results/tables/task3_*.csv` and the
figure is `results/figures/task3_per_class.png`.

## 1. Which representation recognises actions earlier?

Overall, neither. At every observation ratio the three models are within about 4 points of
each other (see `results/tables/early_recognition.csv`). The differences are per action.

A verdict is given only when pose differs from BOTH RGB models and the 95% bootstrap interval
of the difference excludes zero.

| Action | Pose | R(2+1)D | V-JEPA 2 | Verdict |
|---|---|---|---|---|
| falling down | 61.7 | 41.7 | 55.6 | pose earlier |
| staggering | 63.2 | 47.0 | 62.0 | pose ahead of R(2+1)D only |
| jump up | 63.1 | 52.3 | 61.8 | pose ahead of R(2+1)D only |
| headache | 54.1 | 47.8 | 53.4 | pose ahead of R(2+1)D only |
| eat meal | 54.4 | 51.9 | 53.5 | no difference |
| stand up | 94.3 | 95.5 | 96.1 | no difference |
| brush teeth | 60.7 | 56.4 | 64.8 | V-JEPA 2 slightly ahead of pose |
| sit down | 65.4 | 68.3 | 72.4 | V-JEPA 2 ahead of pose |
| kicking something | 60.2 | 71.7 | 60.5 | R(2+1)D ahead of pose only |
| sneeze/cough | 56.2 | 69.1 | 54.4 | R(2+1)D ahead of pose only |
| drink water | 58.6 | 72.4 | 69.5 | RGB earlier |
| brush hair | 58.8 | 74.4 | 68.3 | RGB earlier |

(mean top-1 accuracy, %, over 10-50% observed)

## 2. Body motion vs appearance

- **Whole-body motion favours pose.** Falling down, staggering and jump up are where pose is
  ahead, by 11-20 points over R(2+1)D. At 30% observed R(2+1)D mistakes 35% of falls and 33%
  of staggering clips for kicking; pose makes far fewer of these errors.
- **Hand-held objects favour RGB.** Drink water and brush hair are recognised earlier by both
  RGB models, by 10-16 points. Pose confuses drinking with brushing teeth and eating (16% each
  at 30%): the arm moves to the face in all three and the skeleton does not contain the object.
- **Some hand-to-face actions stay hard for everyone.** Eat meal never reaches 80% for any
  model, and headache, sneeze/cough and brush teeth plateau around 80-90%. These are confused
  with each other by all three models, so neither representation resolves them.
- **Stand up is recognised from the first 10% by all models** (above 92%): the starting pose
  (seated) already identifies it.

## 3. The two RGB models disagree with each other

On whole-body actions V-JEPA 2 behaves like the pose model, not like R(2+1)D (falling down:
55.6 vs 41.7; staggering: 62.0 vs 47.0). On kicking and sneeze/cough it is R(2+1)D that stands
apart. The gap between two RGB models is often as large as the gap between RGB and pose, so
"RGB vs pose" conclusions drawn from a single RGB model would not hold in general.

## 4. Do the modalities fail on the same clips?

No. At 30% observed, pose alone is right on 16% of clips and R(2+1)D alone on 14%; at least one
of them is right on 82%, against 68% and 67% individually. Simply averaging the two models'
scores already gives 75.5% at 30% and 95.1% on full clips (pose 90.7, R(2+1)D 93.0). This is
the headroom Task 5 (fusion) can aim for; the averaged-score number is a first indication, not
a tuned fusion result.

## Limits

- 12 actions, one training run per model. Per-action differences under about 5 points are
  within the bootstrap interval and should not be interpreted.
- The pose model is the joint stream only, and the RGB input is a fixed centre crop in which
  the actor is small. Either choice could shift individual actions.
- Conclusions about motion vs appearance come from accuracy and confusion patterns, not from a
  direct test of what the models attend to.
