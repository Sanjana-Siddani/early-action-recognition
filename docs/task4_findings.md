# Task 4: early recognition under viewpoint changes

Setting: the 12-class NTU benchmark, cut-clip-trained models as in Task 3. "Early" means the
average over 10-50% of the clip observed. Reproduce with `python -m src.evaluation.task4_analysis`;
tables are in `results/tables/task4_*.csv` and the figure is `results/figures/task4_viewpoint.png`.

## Views in NTU

Three cameras film every action at once, and every action is performed twice, facing a
different camera each time. So the camera number alone is not the view:

| | replication 1 | replication 2 |
|---|---|---|
| camera 1 | 45° | 45° |
| camera 2 | side | front |
| camera 3 | front | side |

This matches the NTU paper and was checked on the skeletons: the shoulder line is at about
0°, ±33° and ±51° to the image plane for front, 45° and side (the Kinect flattens side views).
`view_of()` in `src/utils/ntu.py` implements the table.

## 1. All views seen in training: which views are hard?

Models trained on all three cameras (the Task 2-3 models), test accuracy split by view
(`task4_seen_views.csv`, `task4_view_gaps.csv`):

| Model | Front | 45° | Side | Front minus side, 10-50% (95% CI) | Front minus side, full clip |
|---|---|---|---|---|---|
| Pose (CTR-GCN) | 66.2 | 64.6 | 56.7 | **+9.5 [+6.9, +12.1]** | **+6.0 [+3.5, +8.6]** |
| R(2+1)D | 62.6 | 63.0 | 61.4 | +1.3 [-1.4, +4.0] | +1.8 [-0.3, +3.9] |
| V-JEPA 2 | 66.0 | 64.5 | 62.5 | +3.5 [+0.8, +6.1] | +2.5 [-0.1, +4.9] |

(mean top-1 accuracy, %, over 10-50% observed, about 1,100 test clips per view)

- **Pose is the most view-dependent model, not the least.** On side views it loses 9.5
  points early and 6 points on full clips. R(2+1)D is flat across views.
- The likely reason is the sensor, not the model: side-view skeletons are noisier. Within a
  clip, limb lengths vary 17% more than in frontal clips (median coefficient of variation
  0.077 vs 0.066) and joint jitter is 51% higher, as one arm or leg hides the other from the
  Kinect. The RGB models see the same side view without that tracking error.
- Front and 45° do not differ for any model.

## 2. A view never seen in training

Each model was retrained without camera 1, so on cameras 2 and 3 only (front and side
views), and tested on the 1,104 camera-1 (45°) clips of the cross-subject test performers.
The models of section 1 were scored on exactly these clips, so the comparison is paired:
same clips, same performers never seen in training, and the only change is whether the 45°
view was in the training set (`task4_unseen_view.csv`).

The pose model needed its own pretraining for this: the published CTR-GCN checkpoint was
trained on all three cameras. It was pretrained from scratch on NTU-60 (all 60 classes,
cross-subject training performers, cameras 2 and 3) with CTR-GCN's own recipe, reaching 90.1%
on the held-out 60-class camera-1 test set, then fine-tuned on cut clips like the
cross-subject model.

| Model | 45° seen | 45° not seen | Change, 10-50% (95% CI) | Change, full clip |
|---|---|---|---|---|
| Pose (CTR-GCN) | 64.6 | 64.5 | -0.1 [-1.6, +1.2] | +0.7 [-0.6, +2.0] |
| R(2+1)D | 63.0 | 61.7 | -1.3 [-2.8, +0.2] | -1.0 [-2.4, +0.5] |
| V-JEPA 2 | 64.5 | 59.4 | **-5.1 [-6.5, -3.7]** | **-2.0 [-3.4, -0.6]** |

- **Pose does not lose anything on the unseen view**, at any observation ratio (all ten
  intervals include zero).
- **R(2+1)D loses little**, about 1 point, not significant over 10-50% observed.
- **V-JEPA 2 loses 5 points early**, the most at 30% observed (70.5 to 63.0), and 2 points on
  full clips. Its encoder is frozen and only a small probe is trained, so it can only adapt
  to views it was shown; R(2+1)D is fine-tuned end to end.
- Pose vs RGB, paired on clips (`task4_pose_vs_rgb_drop.csv`): pose drops 4.9 points
  [+3.0, +6.9] less than V-JEPA 2, and 1.1 points [-0.9, +3.2] less than R(2+1)D, which is not
  a significant difference.

A plausible reason pose transfers so well: CTR-GCN's training randomly rotates every 3D
skeleton by up to ±17° around each axis. Starting from front and side views, that already
produces skeletons close to the 45° view, so for the pose model this view is not really new.
RGB cannot be rotated like this. This explanation was not tested (it would need a pose model
trained without the rotation).

### Per action (`task4_unseen_view_per_class.csv`)

The overall numbers hide larger per-action shifts, in both directions:

- Pose: only **falling down** drops (-9.1 [-13.3, -4.8]); drink water and jump up improve
  slightly.
- R(2+1)D: **kicking something** (-19.6) and **sneeze/cough** (-19.3) drop sharply, while
  falling down improves by 18.9. The changes cancel out in the mean.
- V-JEPA 2: drops on most actions, worst for **sneeze/cough** (-25.4), falling down (-13.5),
  drink water (-13.3) and jump up (-12.2).

With 92 clips per action and one training run per model, changes under about 5 points should
not be interpreted.

## Answer to the Task 4 questions

- **Viewpoint × observation ratio:** view effects are largest early. The side-view gap for
  pose is 9.5 points over 10-50% observed vs 6.0 on full clips, and the unseen-view drop for
  V-JEPA 2 is 5.1 vs 2.0.
- **Is pose more robust to viewpoint?** It depends on what kind of robustness:
  - Across views that were all seen in training, **no**: pose is the most view-dependent
    model, because the Kinect tracks side-on bodies poorly.
  - For generalising to a new view, **yes compared with V-JEPA 2, and about the same as
    R(2+1)D**: pose loses nothing, R(2+1)D about 1 point, V-JEPA 2 about 5 points early.

## Limits

- One held-out view (45°), which lies between the two training views. A view outside the
  training range (for example training on front + 45° and testing on side) could behave
  differently and was not run.
- Without camera 1 the training set is a third smaller (5,334 vs 8,021 clips). Part of each
  drop may come from less data, not from the missing view; this makes the drops an upper
  bound on the effect of the view.
- The unseen-view pose model starts from our own NTU-60 pretraining, the seen-view one from
  the published checkpoint; the two starting points are not identical.
- The R(2+1)D unseen-view run was interrupted after epoch 3 of 5 and resumed from its
  checkpoint, so its data order differs from an uninterrupted run with the same seed.
- One training run per model, as in Tasks 2-3.
