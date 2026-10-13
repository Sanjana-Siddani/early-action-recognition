"""The single evaluation entry point shared by the pose (CTR-GCN) and RGB pipelines.

    result = evaluate(model, dataloader, observation_ratio=1.0)

Every loader yields (inputs, labels, anything_else) and every model maps `inputs` to class
logits, which is true for both pipelines, so nothing here is modality-specific.

Early recognition (Task 2) only changes `observation_ratio`. A dataset opts in by exposing an
`observation_ratio` attribute that it applies when it builds a sample: only the first
`observation_ratio` fraction of the action is visible. The 12-class RGB and pose datasets do
this; CTR-GCN's own feeders do not. Asking for a ratio other than 1.0 on a dataset without the
attribute raises instead of silently evaluating on the full sequence.
"""
import contextlib

import numpy as np
import torch
import torch.nn.functional as F


def _unwrap(dataset):
    """Look through torch Subset-style wrappers to the dataset that owns `observation_ratio`."""
    while not hasattr(dataset, "observation_ratio") and hasattr(dataset, "dataset"):
        dataset = dataset.dataset
    return dataset


@contextlib.contextmanager
def _observation_ratio(dataloader, ratio):
    """Temporarily set the dataset's observation ratio, restoring it afterwards."""
    dataset = _unwrap(dataloader.dataset)
    if not hasattr(dataset, "observation_ratio"):
        if ratio != 1.0:
            raise NotImplementedError(
                "%s has no `observation_ratio` attribute, so it can only be evaluated on full "
                "sequences (ratio 1.0), not %s" % (type(dataset).__name__, ratio))
        yield
        return
    old = dataset.observation_ratio
    if ratio != old and dataloader.num_workers > 0 and getattr(dataloader, "persistent_workers", False):
        # persistent workers keep their own copy of the dataset, so the change would be ignored
        raise RuntimeError("build the DataLoader with persistent_workers=False (or one loader per "
                           "ratio); persistent workers would silently keep the old ratio")
    dataset.observation_ratio = ratio
    try:
        yield
    finally:
        dataset.observation_ratio = old


@torch.no_grad()
def evaluate(model, dataloader, observation_ratio=1.0, device=None, num_classes=None,
             return_predictions=False):
    """Evaluate `model` on `dataloader` at the given observation ratio.

    Returns a JSON-friendly dict: observation_ratio, n, top1, top5, loss, per_class_acc,
    per_class_n and confusion (rows = true class, columns = predicted class). With
    `return_predictions=True` it also returns per-sample `names`, `labels`, `preds` and `scores`
    (the logits, one row per sample).
    """
    if device is None:
        device = next(model.parameters()).device
    was_training = model.training
    model.eval()

    conf = None
    loss_sum = top5_hits = 0.0
    names, all_labels, all_preds, all_scores = [], [], [], []
    with _observation_ratio(dataloader, observation_ratio):
        for inputs, labels, extra in dataloader:
            logits = model(inputs.float().to(device))
            labels_dev = labels.long().to(device)
            if conf is None:
                num_classes = num_classes or logits.shape[1]
                conf = np.zeros((num_classes, num_classes), dtype=np.int64)
            loss_sum += F.cross_entropy(logits, labels_dev, reduction="sum").item()
            k = min(5, logits.shape[1])
            top5_hits += (logits.topk(k, dim=1).indices == labels_dev[:, None]).any(1).sum().item()
            preds = logits.argmax(1).cpu().numpy()
            np.add.at(conf, (labels.numpy(), preds), 1)
            if return_predictions:
                names.extend(e.item() if hasattr(e, "item") else e for e in extra)  # str or sample index
                all_labels.extend(labels.tolist())
                all_preds.extend(preds.tolist())
                all_scores.extend(logits.float().cpu().tolist())
    model.train(was_training)
    if conf is None:
        raise ValueError("the dataloader yielded no batches")

    n = int(conf.sum())
    support = conf.sum(1)
    result = dict(
        observation_ratio=float(observation_ratio),
        n=n,
        top1=float(conf.trace() / n),
        top5=float(top5_hits / n),
        loss=float(loss_sum / n),
        per_class_acc=(conf.diagonal() / np.maximum(support, 1)).tolist(),
        per_class_n=support.tolist(),
        confusion=conf.tolist(),
    )
    if return_predictions:
        result.update(names=names, labels=all_labels, preds=all_preds, scores=all_scores)
    return result
