# Compute log: model size, cost and run times

All runs on one Apple M5 laptop (PyTorch MPS backend), plugged in, lid open. Times are wall-clock
from the training logs (`experiments/logs/`). FLOPs were counted with `torch.utils.flop_counter`
on one clip and are true FLOPs (2 per multiply-add); papers that quote multiply-adds as "FLOPs"
give half these numbers (e.g. R(2+1)D-18 at 16x112x112 = 40.5 GMACs, as torchvision lists it).
Training compute ~ 3 x forward FLOPs x training clips per epoch.

## 1. The models

| Model | Input per clip | Total params | Trained params | Forward GFLOPs / clip |
|---|---|---|---|---|
| CTR-GCN (pose) | 64 frames x 25 joints x 2 people | 1.43 M | 1.43 M (all) | 3.9 |
| R(2+1)D-18 (RGB) | 16 frames x 112x112 | 31.3 M | 31.3 M (all) | 81.0 |
| V-JEPA 2 ViT-L encoder (RGB, frozen) | 16 frames x 256x256 | 303.9 M | 0 | 1,243 |
| V-JEPA 2 attentive probe | 128 cached tokens x 1024 | 12.6 M | 12.6 M | 0.56 |

- Cut clips cost the same per clip as full clips: every model resamples whatever part of the
  clip it sees to a fixed input length (16 RGB / 64 skeleton frames). The epoch times confirm it.
- V-JEPA 2 runs its encoder once per clip and observation ratio to cache tokens; training and
  evaluating the probe then reads the cache. Encoding speed: about 2.5-3.1 clips/s.

## 2. Tasks 2-4 runs (cross-subject: 8,021 train / 3,296 test clips)

| Run | Epochs | Time / epoch | Total training | Train compute / epoch | Total |
|---|---|---|---|---|---|
| Pose, full-clip training | 0 (published NTU-60 checkpoint) | - | 0 | - | 0 |
| Pose, cut-clip training | 15 | ~218 s | ~55 min | 0.09 PFLOP | 1.4 PFLOP |
| R(2+1)D, full-clip training | 5 | ~2,700 s | 3 h 50 min | 1.95 PFLOP | 9.7 PFLOP |
| R(2+1)D, cut-clip training | 5 | ~2,685 s | 3 h 49 min | 1.95 PFLOP | 9.7 PFLOP |
| V-JEPA 2 probe, full-clip training | 20 | ~6 s (est.) | ~2 min | 0.013 PFLOP | 0.27 PFLOP |
| V-JEPA 2 probe, cut-clip training | 20 | ~6 s (est.) | ~2 min | 0.013 PFLOP | 0.27 PFLOP |

V-JEPA 2 encoding (one-time, forward only):

| What | Clips encoded | Time | Compute |
|---|---|---|---|
| Full clips, train + test | 11,317 | ~75 min | 14 PFLOP |
| Cut training clips, 6 extra ratios | 48,126 | ~4.5 h (~45 min per ratio) | 60 PFLOP |
| Cut test clips, 9 ratios (evaluation) | 29,664 | ~2.7 h (~18 min per ratio) | 37 PFLOP |

The last R(2+1)D epoch is ~300 s longer because it includes the test evaluation. V-JEPA 2 probe
epoch times were not logged for these runs (estimated from file timestamps); the Task 5 runs log them.

Task 4 unseen-view runs (cameras 2+3 only, 5,334 training clips):

| Run | Epochs | Time / epoch | Total |
|---|---|---|---|
| CTR-GCN NTU-60 pretraining, cameras 2+3 (26,676 clips, 60 classes) | 65 | ~657 s | ~12 h, 20 PFLOP |
| Pose cut-clip fine-tuning | 15 | ~137 s | ~35 min |
| R(2+1)D cut-clip | 5 | ~1,790 s | ~2.5 h, 6.5 PFLOP |
| V-JEPA 2 probe | 20 | a few s | under 2 min (reuses cached tokens) |

## 3. Task 5 runs (fusion protocol "csval": 6,448 train / 1,573 validation / 3,296 test clips)

4 of the 20 cross-subject training performers (1, 18, 27, 28) are held out as a validation set
that no model trains on; fusion is fitted and chosen on it, and the test set is used once.
The pose model is also re-pretrained on NTU-60 without these performers: the published
checkpoint had seen them, and on their clips it scores 80.9% at 30% observed against 68.3% on
the real test set, which would make fusion over-trust pose.

| Run | Epochs | Time / epoch | Total | Notes |
|---|---|---|---|---|
| V-JEPA 2 encoding of validation clips, ratios 0.6/0.8/0.9 | - | - | 28 min (~3.0 clips/s) | 4,719 clip encodings, 5.9 PFLOP |
| V-JEPA 2 probe | 20 | 5.7 s | 1.9 min | 0.011 PFLOP / epoch, 0.21 PFLOP total |
| R(2+1)D cut-clip | 5 | 2,205 s (36.8 min) | 3 h 08 min | 1.57 PFLOP / epoch, 7.8 PFLOP total; last epoch +262 s for the test pass |
| CTR-GCN NTU-60 pretraining without validation performers (32,227 clips) | 65 | ~805 s (13.4 min) | ~15.5 h of training (Nov 21 18:28 to Nov 22 09:57, minus ~4.3 h stopped by a PC restart) | 0.37 PFLOP / epoch, ~24 PFLOP total; resumed from its epoch-15 checkpoint; 87.8% on the 60-class NTU-60 test set (published checkpoint: 89.9%) |
| CTR-GCN cut-clip fine-tuning | 15 | 178 s (3.0 min) | 44 min | 0.075 PFLOP / epoch, 1.1 PFLOP total |
| Pose teacher + V-JEPA 2 scores on the 6,448 training clips (7 ratios, for distillation) | - | ~60 s per ratio (pose), ~40 s (V-JEPA 2) | ~12 min | forward only |
| Distilled V-JEPA 2 probe (pose -> RGB), per setting | 20 | ~5.2 s | 1.7 min training, ~9 min with val + test scoring | 6 settings swept: 55 min |
| All fusion methods, 3 model combinations, with cross-validation | - | - | ~9 min on CPU | 0.3-18 s per learned head |

Evaluation time per observation ratio (forward pass only, scores + feature vectors saved):

| Model | 1,573 validation clips | 3,296 test clips | All 10 ratios, val + test |
|---|---|---|---|
| V-JEPA 2 probe (cached tokens) | 21 s | 22 s | ~7 min |
| R(2+1)D | 159 s | 309 s | ~78 min |
| CTR-GCN | 31 s | 41 s | ~12 min |

Wall-clock for the whole Task 5 retraining queue: Nov 21 13:23 to Nov 22 10:55 (~17.2 h of compute).

Retrained single-model accuracy (Task 5 models, test set, %):

| Model | 10% | 30% | 100% |
|---|---|---|---|
| V-JEPA 2 | 34.1 | 68.7 | 89.8 |
| R(2+1)D | 33.8 | 65.2 | 92.1 |
| CTR-GCN (pose) | 31.8 | 69.2 | 91.4 |

## 4. Task 5 fusion heads (the added cost of fusion)

The fusion methods run on the outputs the three models already produce, so fusing costs almost
nothing next to running the models: the largest head is 0.23 M parameters and ~0.0005 GFLOPs per
clip, against 3.9 (pose) + 81 (R(2+1)D) + 1,243 (V-JEPA 2) GFLOPs for the models themselves.

| Fusion method | Learned parameters (all three models) | Fitting time |
|---|---|---|
| Average / geometric mean | 0 | none |
| Learned weights | 2 (3 weights summing to 1) | < 1 s |
| Temperature-calibrated average | 3 | < 1 s |
| Stacking (logistic regression on the 36 log-probabilities) | 444 | ~1 s |
| Confidence gate (hidden 64) | 835 | ~1 s |
| Score gate on features + confidence (hidden 16) | 28,883 | ~2 s |
| Gated fusion on features (hidden 64) | 129,767 | ~3 s |
| Feature MLP (hidden 128) | 231,052 | ~5 s |

Inference cost of the full fused system per clip: 3.9 + 81.0 + 1,243 + 0.56 (probe) = ~1,329 GFLOPs.
Pose + V-JEPA 2 only: ~1,248 GFLOPs; pose + R(2+1)D only: ~85 GFLOPs (15x cheaper).

## 5. Backup task: confidence-based early decision

No model is trained: the rule replays the Task 5 models' saved scores at every 10% step.

| Part | Learned parameters | Time |
|---|---|---|
| Max-probability / margin / entropy / stable rule | 1 (the threshold tau) | none |
| Learned confidence (logistic regression, fusion of three) | 13 (12 weights + bias) | < 1 s |
| Whole analysis (5 predictors x 5 rules, thresholds, bootstrap CIs, figure) | - | ~10 s |

Streaming cost: the models run once per check. At the headline point (fusion, max_prob,
tau = 0.916) a clip is checked 4.3 times on average, so ~4.3 forward passes per clip instead of 1:
~5,700 GFLOPs for all three models, ~350 GFLOPs for pose + R(2+1)D (4.1 checks), against 1,329 and
85 for one prediction at a fixed share. In return, the same accuracy as a fixed 60% needs only 42.7%
of the clip on average.
