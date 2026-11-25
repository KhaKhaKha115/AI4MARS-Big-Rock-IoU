import torch
from torch import nn
from torch.nn import functional as F
from scipy.optimize import linear_sum_assignment
from . import IGNORE_INDEX

def dense_loss(logits, target, config):
    valid = target != IGNORE_INDEX
    if not valid.any():
        return logits.sum() * 0
    safe = target.masked_fill(~valid, 0)
    logp = logits.float().log_softmax(1)
    selected = logp.gather(1, safe[:, None]).squeeze(1)
    weights = torch.ones_like(selected)
    if config.class_weights is not None:
        weights = torch.as_tensor(config.class_weights, device=logits.device)[safe]
    if config.loss == 'focal':
        weights = weights * (1 - selected.exp()).pow(config.focal_gamma)
        loss = -(selected[valid] * weights[valid]).mean()
    else:
        loss = -(selected[valid] * weights[valid]).sum() / weights[valid].sum()
    if config.loss == 'ce_tversky':
        probability = logp.exp()[:, 3][valid]
        truth = (target[valid] == 3).float()
        tp = (probability * truth).sum()
        fp = (probability * (1 - truth)).sum()
        fn = ((1 - probability) * truth).sum()
        score = (tp + 1e-06) / (tp + config.tversky_fp * fp + config.tversky_fn * fn + 1e-06)
        loss = loss + config.tversky_weight * (1 - score)
    return loss

def binary_rock_loss(logits, target):
    valid = target != IGNORE_INDEX
    if not valid.any():
        return logits.sum() * 0
    logits = F.interpolate(logits.float(), size=target.shape[-2:], mode='bilinear', align_corners=False)[:, 0]
    return F.binary_cross_entropy_with_logits(logits[valid], (target[valid] == 3).float())

def _sample_mask_points(logits, coordinates, height, width):
    xy = coordinates[:, [1, 0]].float()
    xy = (xy + 0.5) / xy.new_tensor([width, height]) * 2 - 1
    grid = xy[None, None].expand(logits.shape[0], -1, -1, -1)
    return F.grid_sample(logits[:, None].float(), grid, align_corners=False)[:, 0, 0]

class ValidMaskSetLoss(nn.Module):

    def __init__(self, points=4096, class_weight=2.0, mask_weight=5.0, dice_weight=5.0, no_object_weight=0.1):
        super().__init__()
        self.points = points
        self.class_weight, self.mask_weight, self.dice_weight = (class_weight, mask_weight, dice_weight)
        self.register_buffer('classification_weights', torch.tensor([1.0, 1.0, 1.0, 1.0, no_object_weight]))

    def _single_level(self, masks, classes, target):
        class_numerator = classes.sum() * 0
        class_denominator = classes.new_tensor(0.0)
        mask_loss, dice_loss = (masks.sum() * 0, masks.sum() * 0)
        matched_count = 0
        for b, truth in enumerate(target):
            valid_coordinates = (truth != IGNORE_INDEX).nonzero()
            if not len(valid_coordinates):
                continue
            height, width = truth.shape
            semantic_classes = torch.unique(truth[truth != IGNORE_INDEX])
            point_count = min(self.points, len(valid_coordinates))
            coords = valid_coordinates[torch.randperm(len(valid_coordinates), device=truth.device)[:point_count]]
            with torch.no_grad():
                sampled = _sample_mask_points(masks[b], coords, height, width)
                truth_points = (truth[coords[:, 0], coords[:, 1]][None] == semantic_classes[:, None]).float()
                probability = sampled.sigmoid()
                bce_cost = F.softplus(sampled).mean(-1)[:, None] - sampled @ truth_points.T / point_count
                dice_cost = 1 - (2 * probability @ truth_points.T + 1) / (probability.sum(-1)[:, None] + truth_points.sum(-1)[None] + 1)
                class_cost = -classes[b].float().softmax(-1)[:, semantic_classes]
                costs = self.class_weight * class_cost + self.mask_weight * bce_cost + self.dice_weight * dice_cost
                query_indices, target_indices = linear_sum_assignment(costs.float().cpu().numpy())
            query_indices = torch.as_tensor(query_indices, device=truth.device)
            target_indices = torch.as_tensor(target_indices, device=truth.device)
            class_targets = torch.full((classes.shape[1],), 4, device=truth.device, dtype=torch.long)
            class_targets[query_indices] = semantic_classes[target_indices]
            class_numerator = class_numerator + F.cross_entropy(classes[b].float(), class_targets, weight=self.classification_weights, reduction='sum')
            class_denominator = class_denominator + self.classification_weights[class_targets].sum()
            for query, target_index in zip(query_indices, target_indices):
                candidates = valid_coordinates[torch.randint(len(valid_coordinates), (point_count * 3,), device=truth.device)]
                with torch.no_grad():
                    uncertainty = -_sample_mask_points(masks[b, query][None], candidates, height, width)[0].abs()
                    uncertain_count = int(point_count * 0.75)
                    chosen = candidates[uncertainty.topk(uncertain_count).indices]
                    random_coords = valid_coordinates[torch.randint(len(valid_coordinates), (point_count - uncertain_count,), device=truth.device)]
                    chosen = torch.cat([chosen, random_coords])
                prediction = _sample_mask_points(masks[b, query][None], chosen, height, width)[0]
                labels = (truth[chosen[:, 0], chosen[:, 1]] == semantic_classes[target_index]).float()
                mask_loss = mask_loss + F.binary_cross_entropy_with_logits(prediction, labels)
                probability = prediction.sigmoid()
                dice_loss = dice_loss + 1 - (2 * (probability * labels).sum() + 1) / (probability.sum() + labels.sum() + 1)
                matched_count += 1
        return self.class_weight * class_numerator / class_denominator.clamp_min(1) + self.mask_weight * mask_loss / max(matched_count, 1) + self.dice_weight * dice_loss / max(matched_count, 1)

    def forward(self, output, target):
        loss = self._single_level(output.masks_queries_logits, output.class_queries_logits, target)
        for auxiliary in output.auxiliary_logits or []:
            loss = loss + self._single_level(auxiliary['masks_queries_logits'], auxiliary['class_queries_logits'], target)
        return loss
