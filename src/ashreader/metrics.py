"""Masked, tie-aware within-tile and pooled evaluation metrics."""
import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from .data import sample_batch


def summarize(predictions, labels, masks):
    pooled_y, pooled_p, constants, rows = [], [], [], []
    for index, (prediction, label, mask) in enumerate(zip(predictions, labels, masks, strict=True)):
        if prediction.shape != label.shape or label.shape != mask.shape:
            raise ValueError("Prediction, label and mask shapes must agree")
        if not np.isfinite(prediction).all() or not np.isin(label, [0, 1]).all() or not np.isin(mask, [0, 1]).all():
            raise ValueError("Invalid predictions, binary labels or mask")
        p = prediction[mask > 0]
        y = label[mask > 0].astype("u1")
        if not len(y):
            raise ValueError("Every tile needs at least one masked pixel")
        pooled_y.append(y)
        pooled_p.append(p)
        constants.append(np.full_like(p, p.mean()))
        if y.min() != y.max():
            rows.append(dict(tile=index, auc=float(roc_auc_score(y, p)),
                             ap_lift=float(average_precision_score(y, p) - y.mean()), prevalence=float(y.mean())))
    if not rows:
        raise ValueError("At least one masked mixed-class tile is required")
    y = np.concatenate(pooled_y)
    p = np.concatenate(pooled_p)
    aucs = np.array([row["auc"] for row in rows])
    return dict(mean_within_auc=float(aucs.mean()), median_within_auc=float(np.median(aucs)),
                pooled_ap=float(average_precision_score(y, p)), constant_ap=float(average_precision_score(y, np.concatenate(constants))),
                mean_within_ap_lift=float(np.mean([row["ap_lift"] for row in rows])),
                fraction_auc_above_half=float((aucs > 0.5).mean()), mixed_tiles=len(rows),
                total_tiles=len(pooled_y), masked_pixels=len(y), ink_fraction=float(y.mean()), tiles=rows)


@torch.no_grad()
def evaluate(model, paths, batch_size=8):
    model.eval()
    predictions, labels, masks = [], [], []
    for start in range(0, len(paths), batch_size):
        x, y, m = sample_batch(paths[start:start + batch_size])
        predictions.extend(model(x).sigmoid().numpy())
        labels.extend(y.numpy())
        masks.extend(m.numpy())
    return summarize(predictions, labels, masks)
