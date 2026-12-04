from types import SimpleNamespace
import torch
from torch.nn import functional as F
from ai4mars.losses import dense_loss
OBJECTIVES = ('ce', 'focal', 'ce_tversky')

def dense_config(config, objective):
    if objective not in OBJECTIVES:
        raise ValueError(f'Unknown dense objective: {objective}')
    from dataclasses import replace
    return replace(config, loss='cross_entropy' if objective == 'ce' else objective, class_weights=None)

def supervision_loss(output, target, config, objective, set_criterion, mask_dense_weight=1.0):
    loss = dense_loss(output['logits'], target, dense_config(config, objective))
    if config.model != 'mask2former':
        return loss
    native = output['set_output']
    with torch.autocast(device_type=output['logits'].device.type, enabled=False):
        prepared = SimpleNamespace(masks_queries_logits=native.masks_queries_logits.float(), class_queries_logits=native.class_queries_logits.float(), auxiliary_logits=[{key: value.float() for key, value in level.items()} for level in native.auxiliary_logits or []])
        native_loss = set_criterion(prepared, target)
    return native_loss + mask_dense_weight * loss

def teacher_consistency(student_logits, teacher_logits, target, confidence=0.8, temperature=2.0):
    teacher_logits = teacher_logits.detach().float()
    if teacher_logits.shape[-2:] != target.shape[-2:]:
        teacher_logits = F.interpolate(teacher_logits, size=target.shape[-2:], mode='bilinear', align_corners=False)
    if student_logits.shape[-2:] != target.shape[-2:]:
        student_logits = F.interpolate(student_logits.float(), size=target.shape[-2:], mode='bilinear', align_corners=False)
    probability = teacher_logits.softmax(1)
    certainty, prediction = probability.max(1)
    eligible = (target != 255) & (target != 3) & (prediction == target) & (certainty >= confidence)
    if not eligible.any():
        return student_logits.sum() * 0
    divergence = F.kl_div(F.log_softmax(student_logits.float() / temperature, dim=1), F.softmax(teacher_logits / temperature, dim=1), reduction='none').sum(1)
    return divergence[eligible].mean() * temperature ** 2
