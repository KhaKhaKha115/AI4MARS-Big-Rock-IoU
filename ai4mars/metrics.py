import numpy as np
import torch
from . import CLASS_NAMES, IGNORE_INDEX

class SegmentationMetrics:

    def __init__(self):
        self.confusion = np.zeros((4, 4), dtype=np.int64)

    def update(self, prediction, target):
        if isinstance(prediction, torch.Tensor):
            prediction = prediction.detach().cpu().numpy()
        if isinstance(target, torch.Tensor):
            target = target.detach().cpu().numpy()
        prediction, target = (np.asarray(prediction), np.asarray(target))
        if prediction.shape != target.shape:
            raise ValueError('Prediction and target shapes must match')
        valid = target != IGNORE_INDEX
        gt, pred = (target[valid].astype(np.int64), prediction[valid].astype(np.int64))
        if np.any((gt < 0) | (gt > 3) | (pred < 0) | (pred > 3)):
            raise ValueError('Expected class IDs 0..3 at valid pixels')
        self.confusion += np.bincount(gt * 4 + pred, minlength=16).reshape(4, 4)

    def compute(self):
        cm = self.confusion
        tp = np.diag(cm)
        support, predicted = (cm.sum(1), cm.sum(0))
        union = support + predicted - tp
        divide = lambda a, b: np.divide(a, b, out=np.full(4, np.nan), where=b != 0)
        iou, precision, recall = (divide(tp, union), divide(tp, predicted), divide(tp, support))
        finite = lambda x: None if not np.isfinite(x) else float(x)
        result = {'miou': finite(np.mean(iou)) if np.all(union > 0) else None, 'pixel_accuracy': float(tp.sum() / cm.sum()) if cm.sum() else None, 'big_rock_precision': finite(precision[3]), 'big_rock_recall': finite(recall[3]), 'valid_pixels': int(cm.sum()), 'confusion_matrix': cm.tolist()}
        for index, name in enumerate(CLASS_NAMES):
            result[f'iou_{name}'] = finite(iou[index])
            result[f'support_{name}'] = int(support[index])
        return result

def compare_with_baseline(candidate, baseline):
    for key in ('manifest_fingerprint', 'score_resolution', 'split'):
        if key in candidate and key in baseline and (candidate[key] != baseline[key]):
            raise ValueError(f'Cannot compare results with different {key}')
    keys = ['miou'] + [f'iou_{name}' for name in CLASS_NAMES]
    deltas = {key: candidate[key] - baseline[key] if candidate.get(key) is not None and baseline.get(key) is not None else None for key in keys}
    preservation = ['miou', 'iou_soil', 'iou_bedrock', 'iou_sand']
    accepted = all((deltas[k] is not None and deltas[k] >= 0 for k in preservation)) and deltas['iou_big_rock'] is not None and (deltas['iou_big_rock'] > 0)
    return {'deltas': deltas, 'preserves_classes_and_improves_rock': accepted, 'exceeds_paper_13_percent': (candidate.get('iou_big_rock') or 0) > 0.13 if candidate.get('split') == 'm1' and candidate.get('paper_comparable') is True else None, 'above_13_percent_reference': (candidate.get('iou_big_rock') or 0) > 0.13 if candidate.get('split') == 'm1' else None}
