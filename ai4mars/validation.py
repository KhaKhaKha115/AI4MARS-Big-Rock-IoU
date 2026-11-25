import gc
import time
import torch
from .config import baseline_config
from .models import build_model, freeze_batch_norm
from .losses import ValidMaskSetLoss, dense_loss
from .training import seed_everything

def model_smoke_test(architecture):
    seed_everything(42)
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(min(previous_threads, 2))
    try:
        config = baseline_config(architecture, 64).changed(pretrained=False, require_cuda=False, mask_points=32)
        started = time.perf_counter()
        model = build_model(config).cpu().train()
        freeze_batch_norm(model)
        image = torch.rand(1, 3, 64, 64)
        target = torch.randint(0, 4, (1, 64, 64))
        target[:, :8] = 255
        output = model(image)
        loss = ValidMaskSetLoss(32)(output['set_output'], target) if architecture == 'mask2former' else dense_loss(output['logits'], target, config)
        loss.backward()
        gradients_finite = all((torch.isfinite(p.grad).all().item() for p in model.parameters() if p.grad is not None))
        result = {'model': architecture, 'fixture': 'SYNTHETIC SOFTWARE CHECK ONLY; not AI4MARS performance', 'parameters': sum((p.numel() for p in model.parameters())), 'output_shape': list(output['logits'].shape), 'finite_loss': bool(torch.isfinite(loss)), 'finite_gradients': gradients_finite, 'fixture_loss': float(loss.detach()), 'seconds': round(time.perf_counter() - started, 2)}
        if not result['finite_loss'] or not gradients_finite:
            raise AssertionError(result)
        return result
    finally:
        torch.set_num_threads(previous_threads)
        gc.collect()
