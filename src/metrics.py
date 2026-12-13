"""Confusion-matrix based segmentation metrics. IoU = TP / (TP + FP + FN)."""
import numpy as np
import torch

from src.palette import IGNORE_INDEX, NUM_CLASSES


def confusion_matrix(pred, target, num_classes=NUM_CLASSES, ignore_index=IGNORE_INDEX):
    """pred, target: integer tensors of the same shape. Returns (C, C) tensor, rows = truth, cols = prediction."""
    keep = target != ignore_index
    idx = target[keep] * num_classes + pred[keep]
    return torch.bincount(idx, minlength=num_classes ** 2).reshape(num_classes, num_classes)


def iou_from_confusion(cm):
    """Per-class IoU (NaN for a class absent from both truth and prediction) and their mean."""
    cm = np.asarray(cm, dtype=np.float64)
    tp = np.diag(cm)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    denom = tp + fp + fn
    with np.errstate(invalid="ignore", divide="ignore"):
        iou = np.where(denom > 0, tp / denom, np.nan)
    return iou, float(np.nanmean(iou))
