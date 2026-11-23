"""Fusion methods for Task 5. None of them is told the observation ratio: in real use the fraction
of the action seen so far is unknown (the action's length is), so fusion must work from the
model outputs alone. (The per-ratio weights are the one exception, kept only as a reference.)

Score level (the frozen models' class probabilities):
    average      - equal-weight mean of the probabilities
    geometric    - equal-weight mean of the log-probabilities (product of experts)
    temp_average - average after per-model temperature scaling fitted on validation (calibration)
    weighted     - one weight per model, fitted on validation (grid over the simplex)
    per_ratio    - one weight set per observation ratio (needs the ratio: reference only)
    stacking     - multinomial logistic regression on the concatenated log-probabilities

Feature level (the vectors entering each frozen model's final layer, F_RGB and F_Pose):
    mlp          - concatenate, then a 2-layer MLP
    gated        - each modality gets its own small classifier; a gate looks at all features and
                   outputs one weight per modality per clip, and the prediction is the weighted sum
                   of the modality classifiers' logits, so the gate shows which modality is trusted
    score_gate   - like gated, but the modality classifiers are the frozen models' own: only the
                   gate is learned (from features + each model's confidence), see ScoreGate
    conf_gate    - score_gate whose gate sees only each model's confidence, no features
All feature-level heads use modality dropout: in training each modality is hidden with
probability `p_drop` (at least one is kept), so the head cannot rely on a single input.
"""
import itertools

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.fusion.data import softmax


# ---------------------------------------------------------------- score level

def average(logits, models):
    return np.mean([softmax(logits[m]) for m in models], 0)


def geometric(logits, models):
    return softmax(np.mean([np.log(softmax(logits[m]) + 1e-8) for m in models], 0))


def fit_temperatures(logits, models, y, grid=np.exp(np.linspace(np.log(0.25), np.log(4), 41))):
    """Per model, the temperature that minimises validation NLL (standard temperature scaling)."""
    def nll(l, t):
        return -np.log(softmax(l / t)[np.arange(len(y)), y] + 1e-12).mean()
    return {m: float(min(grid, key=lambda t: nll(logits[m], t))) for m in models}


def temp_average(logits, models, temps):
    return np.mean([softmax(logits[m] / temps[m]) for m in models], 0)


def simplex_grid(k, step=0.05):
    n = int(round(1 / step))
    return [np.array(c) / n for c in itertools.product(range(n + 1), repeat=k) if sum(c) == n]


def fit_weights(logits, models, y, step=0.05):
    probs = np.stack([softmax(logits[m]) for m in models])          # (M, N, C)
    best, best_acc = None, -1
    for w in simplex_grid(len(models), step):
        acc = ((np.tensordot(w, probs, 1)).argmax(1) == y).mean()
        if acc > best_acc + 1e-12:
            best, best_acc = w, acc
    return best


def weighted(logits, models, w):
    return np.tensordot(w, np.stack([softmax(logits[m]) for m in models]), 1)


def fit_per_ratio(logits, models, y, ratio, step=0.05):
    return {r: fit_weights({m: logits[m][ratio == r] for m in models}, models, y[ratio == r], step)
            for r in np.unique(ratio)}


def per_ratio(logits, models, ratio, ws):
    out = np.zeros_like(logits[models[0]])
    for r, w in ws.items():
        out[ratio == r] = weighted({m: logits[m][ratio == r] for m in models}, models, w)
    return out


# ---------------------------------------------------------------- learned heads

class FeatureMLP(nn.Module):
    def __init__(self, dims, num_classes, hidden=256, dropout=0.5):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(sum(dims), hidden), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, num_classes))

    def forward(self, xs, keep):
        return self.net(torch.cat([x * k[:, None] for x, k in zip(xs, keep.T)], 1)), None


class GatedFusion(nn.Module):
    def __init__(self, dims, num_classes, hidden=256, dropout=0.5):
        super().__init__()
        self.enc = nn.ModuleList(nn.Sequential(nn.Linear(d, hidden), nn.GELU(), nn.Dropout(dropout)) for d in dims)
        self.cls = nn.ModuleList(nn.Linear(hidden, num_classes) for _ in dims)
        self.gate = nn.Sequential(nn.Linear(hidden * len(dims), hidden), nn.GELU(), nn.Linear(hidden, len(dims)))

    def forward(self, xs, keep):
        hs = [enc(x) * k[:, None] for enc, x, k in zip(self.enc, xs, keep.T)]
        per = torch.stack([c(h) for c, h in zip(self.cls, hs)], 1)                  # (B, M, C)
        g = self.gate(torch.cat(hs, 1)).masked_fill(keep == 0, float("-inf")).softmax(1)   # (B, M)
        return (g[:, :, None] * per).sum(1), (g, per)


class ScoreGate(nn.Module):
    """Gated mixture of the frozen models' own predictions: only the gate is learned.

    For each clip the gate outputs one weight per model and the prediction is the weighted mixture
    of the models' probabilities. The models' classifiers stay as trained (on 6,448 clips), so far
    fewer parameters are fitted on the small validation set than in `mlp` / `gated`. The gate sees
    each model's confidence (max probability, margin, entropy) and, unless `use_features` is off,
    its feature vector as well.
    """

    def __init__(self, dims, num_classes, hidden=64, dropout=0.3, use_features=True):
        super().__init__()
        self.use_features = use_features
        m = len(dims)
        inp = 3 * m + (sum(dims) if use_features else 0)
        self.gate = nn.Sequential(nn.Linear(inp, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, m))

    def forward(self, xs, keep, logp, conf):
        h = torch.cat(([x * k[:, None] for x, k in zip(xs, keep.T)] if self.use_features else []) + [conf], 1)
        g = self.gate(h).masked_fill(keep == 0, float("-inf")).softmax(1)                # (B, M)
        return torch.logsumexp(torch.log(g + 1e-8)[:, :, None] + logp, 1), (g, None)    # log mixture


def confidence(logps):
    """Per model: max probability, top-1 minus top-2 margin, entropy -> (N, 3M)."""
    out = []
    for lp in logps:
        p = np.exp(lp)
        top = np.sort(p, 1)
        out += [top[:, -1], top[:, -1] - top[:, -2], -(p * lp).sum(1)]
    return np.stack(out, 1).astype(np.float32)


HEADS = dict(mlp=FeatureMLP, gated=GatedFusion, score_gate=ScoreGate,
             conf_gate=lambda dims, c, hidden, dropout: ScoreGate(dims, c, hidden, dropout, use_features=False))
SCORE_HEADS = ("score_gate", "conf_gate")


class Standardizer:
    def __init__(self, xs):
        self.mu = [x.mean(0) for x in xs]
        self.sd = [x.std(0) + 1e-6 for x in xs]

    def __call__(self, xs):
        return [torch.from_numpy((x - m) / s).float() for x, m, s in zip(xs, self.mu, self.sd)]


def score_inputs(logits):
    """Frozen models' log-probabilities (N, M, C) and their confidence statistics (N, 3M)."""
    logps = [np.log(softmax(l) + 1e-8).astype(np.float32) for l in logits]
    return np.stack(logps, 1), confidence(logps)


def train_head(kind, xs, y, cfg, seed=0, eval_xs=None, eval_epochs=None, logits=None, eval_logits=None):
    """Train a fusion head on feature lists `xs` (one array per modality).

    Score heads (`score_gate`, `conf_gate`) also need the frozen models' `logits` (one array per
    modality). Returns (model, standardizer, snapshots): if `eval_xs` is given, snapshots holds
    the predicted probabilities on it after each epoch in `eval_epochs` (so several training
    lengths are compared from one run).
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    score = kind in SCORE_HEADS
    if score:
        LP, conf = score_inputs(logits)
        std = Standardizer(xs + [conf])
        *X, C = std(xs + [conf])
        LP = torch.from_numpy(LP)
    else:
        std = Standardizer(xs)
        X = std(xs)
    Y = torch.from_numpy(y).long()
    model = HEADS[kind]([x.shape[1] for x in xs], int(y.max()) + 1, cfg["hidden"], cfg["dropout"])
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.get("lr", 1e-3), weight_decay=cfg.get("wd", 1e-2))
    epochs = max(eval_epochs) if eval_epochs else cfg["epochs"]
    n, bs, m = len(Y), cfg.get("batch", 256), len(xs)
    snapshots = {}
    for ep in range(1, epochs + 1):
        model.train()
        for idx in torch.from_numpy(rng.permutation(n)).split(bs):
            keep = torch.from_numpy((rng.random((len(idx), m)) >= cfg["p_drop"]).astype(np.float32))
            none = keep.sum(1) == 0                                     # keep at least one modality
            keep[none, torch.from_numpy(rng.integers(0, m, int(none.sum())))] = 1
            if score:
                out, extra = model([x[idx] for x in X], keep, LP[idx], C[idx])
                loss = F.nll_loss(out, Y[idx])                          # out = log mixture probabilities
            else:
                out, extra = model([x[idx] for x in X], keep)
                loss = F.cross_entropy(out, Y[idx])
            if kind == "gated":                                         # keep every modality expert useful
                per = extra[1]
                loss = loss + 0.5 * sum(F.cross_entropy(per[:, j][keep[:, j] > 0], Y[idx][keep[:, j] > 0])
                                        for j in range(m) if keep[:, j].any()) / m
            opt.zero_grad()
            loss.backward()
            opt.step()
        if eval_xs is not None and ep in eval_epochs:
            snapshots[ep] = predict(model, std, eval_xs, logits=eval_logits)[0]
    return model, std, snapshots


@torch.no_grad()
def predict(model, std, xs, keep=None, logits=None):
    """(probabilities, gate weights or None). `keep` (N, M) hides modalities, e.g. to test one alone."""
    model.eval()
    keep = torch.ones(len(xs[0]), len(xs)) if keep is None else torch.as_tensor(keep, dtype=torch.float32)
    if isinstance(model, ScoreGate):
        LP, conf = score_inputs(logits)
        *X, C = std(xs + [conf])
        out, extra = model(X, keep, torch.from_numpy(LP), C)
        prob = out.exp()
    else:
        out, extra = model(std(xs), keep)
        prob = out.softmax(1)
    gates = extra[0].numpy() if extra is not None and extra[0] is not None else None
    return prob.numpy(), gates


# ---------------------------------------------------------------- stacking

def fit_stacking(logits, models, y, wd=1e-3, epochs=300, seed=0):
    torch.manual_seed(seed)
    X = torch.from_numpy(np.concatenate([np.log(softmax(logits[m]) + 1e-8) for m in models], 1)).float()
    Y = torch.from_numpy(y).long()
    lin = nn.Linear(X.shape[1], int(y.max()) + 1)
    opt = torch.optim.LBFGS(lin.parameters(), max_iter=epochs, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(lin(X), Y) + wd * lin.weight.pow(2).sum()
        loss.backward()
        return loss
    opt.step(closure)
    return lin


@torch.no_grad()
def stacking(lin, logits, models):
    X = torch.from_numpy(np.concatenate([np.log(softmax(logits[m]) + 1e-8) for m in models], 1)).float()
    return lin(X).softmax(1).numpy()
