from dataclasses import asdict, dataclass, replace
import json
from pathlib import Path

@dataclass
class ExperimentConfig:
    model: str = 'deeplabv3plus'
    method: str = 'baseline'
    run_name: str = 'deeplabv3plus_baseline_512_seed42'
    image_size: int = 512
    seed: int = 42
    epochs: int = 100
    patience: int = 10
    batch_size: int = 2
    accumulation_steps: int = 4
    learning_rate: float = 0.001
    weight_decay: float = 0.0001
    optimizer: str = 'sgd'
    backbone_lr_factor: float = 1.0
    warmup_epochs: int = 0
    workers: int = 0
    mixed_precision: bool = True
    require_cuda: bool = True
    pretrained: bool = True
    pretrained_revision: str | None = None
    freeze_batch_norm: bool = True
    loss: str = 'cross_entropy'
    focal_gamma: float = 2.0
    class_weights: tuple[float, ...] | None = None
    tversky_weight: float = 0.5
    tversky_fp: float = 0.3
    tversky_fn: float = 0.7
    binary_head: bool = False
    binary_loss_weight: float = 0.25
    rock_sample_probability: float = 0.0
    crop_mode: str = 'resize'
    rock_crop_probability: float = 0.0
    hard_negative_ids: tuple[str, ...] = ()
    hard_negative_probability: float = 0.0
    max_gradient_norm: float = 1.0
    mask_points: int = 4096

    def validate(self):
        if self.model not in {'deeplabv3plus', 'segformer', 'mask2former'}:
            raise ValueError('Unknown model')
        if self.image_size < 32 or self.image_size % 32:
            raise ValueError('image_size must be a positive multiple of 32')
        if min(self.epochs, self.patience, self.batch_size, self.accumulation_steps, self.mask_points) < 1:
            raise ValueError('Epochs, patience, batch size, accumulation and points must be positive')
        if self.learning_rate <= 0 or self.weight_decay < 0 or self.workers < 0:
            raise ValueError('Invalid learning rate, weight decay or worker count')
        if self.optimizer not in {'sgd', 'adamw'}:
            raise ValueError('optimizer must be sgd or adamw')
        if self.crop_mode not in {'resize', 'native_crop'}:
            raise ValueError('crop_mode must be resize or native_crop')
        if self.loss not in {'cross_entropy', 'weighted_cross_entropy', 'focal', 'ce_tversky', 'set_matching'}:
            raise ValueError('Unknown loss')
        if (self.model == 'mask2former') != (self.loss == 'set_matching'):
            raise ValueError('Mask2Former uses set_matching; dense models use a dense loss')
        if self.loss == 'weighted_cross_entropy' and self.class_weights is None:
            raise ValueError('Compute class weights from the training manifest first')
        if self.class_weights is not None and (len(self.class_weights) != 4 or min(self.class_weights) <= 0):
            raise ValueError('class_weights must contain four positive weights')
        probabilities = (self.rock_sample_probability, self.hard_negative_probability, self.rock_crop_probability)
        if any((not 0 <= p <= 1 for p in probabilities)):
            raise ValueError('Sampling probabilities must be between zero and one')
        if self.rock_sample_probability + self.hard_negative_probability > 1:
            raise ValueError('Rock and hard-negative probabilities cannot sum above one')
        if self.hard_negative_probability and (not self.hard_negative_ids):
            raise ValueError('Hard-negative sampling needs IDs mined from the training split')
        if self.tversky_fp < 0 or self.tversky_fn < 0 or self.tversky_fp + self.tversky_fn <= 0:
            raise ValueError('Invalid Tversky penalties')
        return self

    def to_dict(self):
        return asdict(self)

    def save(self, path):
        Path(path).write_text(json.dumps(self.to_dict(), indent=2) + '\n', encoding='utf-8')

    def changed(self, **kwargs):
        return replace(self, **kwargs).validate()

def baseline_config(model, image_size=512, seed=42):
    settings = {'model': model, 'image_size': image_size, 'seed': seed, 'run_name': f'{model}_baseline_{image_size}_seed{seed}'}
    if model == 'segformer':
        settings.update(optimizer='adamw', learning_rate=6e-05, backbone_lr_factor=1.0, warmup_epochs=2)
    elif model == 'mask2former':
        settings.update(optimizer='adamw', learning_rate=0.0001, backbone_lr_factor=0.1, batch_size=1, accumulation_steps=8, loss='set_matching', warmup_epochs=2)
    return ExperimentConfig(**settings).validate()
