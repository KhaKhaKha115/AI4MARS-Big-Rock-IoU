import importlib
import importlib.metadata
import os
import platform
import subprocess
import sys
REFERENCE_VERSIONS = {'torch': '2.8.0', 'torchvision': '0.23.0', 'transformers': '5.4.0', 'numpy': '2.2.3', 'pandas': '3.0.2', 'matplotlib': '3.10.1', 'scipy': '1.16.1', 'Pillow': None, 'ipykernel': '7.4.0'}

def check_packages():
    rows = []
    for name, reference in REFERENCE_VERSIONS.items():
        try:
            actual = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            actual = None
        rows.append({'package': name, 'installed': actual, 'reference_tested': reference, 'status': 'missing' if actual is None else 'reference' if actual.split('+')[0] == reference else 'check compatibility'})
    return rows

def check_environment(test_model_imports=True):
    result = {'python': sys.version, 'platform': platform.platform()}
    result.update(executable=sys.executable, conda_environment=os.environ.get('CONDA_DEFAULT_ENV'), conda_prefix=os.environ.get('CONDA_PREFIX'), package_checks=check_packages())
    result.update(cuda_operation_passed=False, cuda_available=False)
    try:
        import torch
        result['cuda_available'] = torch.cuda.is_available()
        result['torch_cuda_runtime'] = torch.version.cuda
        if torch.cuda.is_available():
            result['gpu'] = torch.cuda.get_device_name(0)
            result['gpu_memory_gib'] = torch.cuda.get_device_properties(0).total_memory / 1024 ** 3
            x = torch.eye(4, device='cuda')
            result['cuda_operation_passed'] = bool(torch.allclose(x @ x, x))
    except Exception as error:
        result['torch_error'] = f'{type(error).__name__}: {error}'
    result['model_imports'] = {}
    if test_model_imports:
        for module, names in {'torchvision.models': ['resnet101'], 'transformers': ['SegformerForSemanticSegmentation', 'Mask2FormerForUniversalSegmentation', 'SwinBackbone']}.items():
            try:
                imported = importlib.import_module(module)
                for name in names:
                    getattr(imported, name)
                result['model_imports'][module] = 'passed'
            except Exception as error:
                result['model_imports'][module] = f'{type(error).__name__}: {error}'
    essentials = {'torch', 'torchvision', 'transformers', 'numpy', 'pandas', 'matplotlib', 'scipy', 'Pillow'}
    dependencies_present = all((row['installed'] for row in result['package_checks'] if row['package'] in essentials))
    result['python_supported'] = sys.version_info >= (3, 11)
    result['ready_for_gpu_training'] = result['cuda_operation_passed'] and dependencies_present and result['python_supported'] and all((v == 'passed' for v in result['model_imports'].values()))
    return result

def install_missing_packages():
    missing = [r for r in check_packages() if r['installed'] is None and r['package'] not in {'torch', 'torchvision'}]
    specs = [f'{r['package']}=={r['reference_tested']}' if r['reference_tested'] else r['package'] for r in missing]
    if specs:
        subprocess.check_call([sys.executable, '-m', 'pip', 'install', *specs])
        print("Installed missing packages in this kernel's environment. Restart the kernel and rerun checks.")
    else:
        print('No missing non-PyTorch packages. CUDA torch/torchvision remain managed by your Conda environment.')
