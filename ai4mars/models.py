import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet101, ResNet101_Weights
from torchvision.models.segmentation.deeplabv3 import ASPP
from . import CLASS_NAMES

def _conv(in_channels, out_channels, kernel=3):
    return nn.Sequential(nn.Conv2d(in_channels, out_channels, kernel, padding=kernel // 2, bias=False), nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True))

class DeepLabV3Plus(nn.Module):

    def __init__(self, pretrained):
        super().__init__()
        self.backbone = resnet101(weights=ResNet101_Weights.IMAGENET1K_V2 if pretrained else None, replace_stride_with_dilation=[False, False, True])
        self.backbone.fc = nn.Identity()
        self.aspp = ASPP(2048, [6, 12, 18], out_channels=256)
        self.low_projection = _conv(256, 48, 1)
        self.decoder = nn.Sequential(_conv(304, 256), _conv(256, 256), nn.Dropout(0.1))
        self.classifier = nn.Conv2d(256, 4, 1)

    def forward(self, image):
        b = self.backbone
        x = b.maxpool(b.relu(b.bn1(b.conv1(image))))
        low = b.layer1(x)
        x = b.layer4(b.layer3(b.layer2(low)))
        high = F.interpolate(self.aspp(x), size=low.shape[-2:], mode='bilinear', align_corners=False)
        features = self.decoder(torch.cat([high, self.low_projection(low)], 1))
        return (self.classifier(features), features)

class TerrainModel(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.architecture = config.model
        self.pretraining = {'enabled': config.pretrained, 'scope': 'ImageNet encoder only'}
        label_map = dict(enumerate(CLASS_NAMES))
        if config.model == 'deeplabv3plus':
            self.network = DeepLabV3Plus(config.pretrained)
            channels = 256
            self.pretraining['source'] = ResNet101_Weights.IMAGENET1K_V2.url
        elif config.model == 'segformer':
            from transformers import SegformerConfig, SegformerForSemanticSegmentation
            if config.pretrained:
                self.network = SegformerForSemanticSegmentation.from_pretrained('nvidia/mit-b0', revision=config.pretrained_revision, num_labels=4, id2label=label_map, label2id={v: k for k, v in label_map.items()}, ignore_mismatched_sizes=True)
            else:
                self.network = SegformerForSemanticSegmentation(SegformerConfig(num_labels=4, id2label=label_map, label2id={v: k for k, v in label_map.items()}, hidden_sizes=[32, 64, 160, 256], depths=[2, 2, 2, 2], num_attention_heads=[1, 2, 5, 8], decoder_hidden_size=256, semantic_loss_ignore_index=255))
            channels = 32
            self.pretraining.update(source='nvidia/mit-b0', resolved_revision=self.network.config._commit_hash)
        else:
            from transformers import Mask2FormerConfig, Mask2FormerForUniversalSegmentation, SwinConfig, SwinBackbone
            backbone_config = SwinConfig(image_size=224, embed_dim=96, depths=[2, 2, 6, 2], num_heads=[3, 6, 12, 24], window_size=7, out_features=['stage1', 'stage2', 'stage3', 'stage4'], drop_path_rate=0.2)
            self.network = Mask2FormerForUniversalSegmentation(Mask2FormerConfig(backbone_config=backbone_config, num_labels=4, id2label=label_map, label2id={v: k for k, v in label_map.items()}, train_num_points=config.mask_points, output_auxiliary_logits=True))
            if config.pretrained:
                encoder = SwinBackbone.from_pretrained('microsoft/swin-tiny-patch4-window7-224', revision=config.pretrained_revision, out_features=['stage1', 'stage2', 'stage3', 'stage4'])
                self.network.model.pixel_level_module.encoder = encoder
                self.pretraining['resolved_revision'] = encoder.config._commit_hash
            channels = self.network.config.mask_feature_size
            self.pretraining['source'] = 'microsoft/swin-tiny-patch4-window7-224'
        self.rock_head = nn.Conv2d(channels, 1, 1) if config.binary_head else None

    def forward(self, image):
        native_output = None
        if self.architecture == 'deeplabv3plus':
            logits, features = self.network(image)
        elif self.architecture == 'segformer':
            output = self.network(pixel_values=image, output_hidden_states=True)
            logits, features = (output.logits, output.hidden_states[0])
        else:
            native_output = self.network(pixel_values=image, output_auxiliary_logits=True)
            probabilities = native_output.class_queries_logits.float().softmax(-1)[..., :4]
            masks = native_output.masks_queries_logits.float().sigmoid()
            scores = torch.einsum('bqc,bqhw->bchw', probabilities, masks)
            logits = scores.clamp_min(1e-08).log()
            features = native_output.pixel_decoder_last_hidden_state
        logits = F.interpolate(logits.float(), size=image.shape[-2:], mode='bilinear', align_corners=False)
        return {'logits': logits, 'rock_logits': self.rock_head(features) if self.rock_head is not None else None, 'set_output': native_output}

def build_model(config):
    config.validate()
    return TerrainModel(config)

def freeze_batch_norm(model):
    for layer in model.modules():
        if isinstance(layer, nn.modules.batchnorm._BatchNorm):
            layer.eval()
