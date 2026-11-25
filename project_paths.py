"""Shared paths for the website, training programs and standalone tools."""
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent

def configure_imports():
    folders = ['web']
    folders += ['training/deeplab/' + name for name in
                ('scripts', 'data_preparation', 'experiments', 'automation', 'monitoring', 'evaluation')]
    folders += ['tools/' + name for name in ('data_checks','model_checks','evaluation','packaging','reports','poster')]
    for folder in folders:
        path = str(PROJECT_ROOT / folder)
        if path not in sys.path:
            sys.path.insert(0, path)

def checkpoint_path(path):
    """Keep DeepLab run checkpoints beside other model weights, separate from logs."""
    path = Path(path)
    absolute = path if path.is_absolute() else PROJECT_ROOT / path
    try:
        relative = absolute.relative_to(PROJECT_ROOT / 'runs/deeplab')
    except ValueError:
        return path
    return PROJECT_ROOT / 'models/deeplabv3plus/versions/runs' / relative

def run_directory(path):
    """Find logs for a checkpoint, including checkpoints stored separately."""
    path = Path(path)
    absolute = path if path.is_absolute() else PROJECT_ROOT / path
    try:
        relative = absolute.relative_to(PROJECT_ROOT / 'models/deeplabv3plus/versions/runs')
    except ValueError:
        return path.parent
    return (PROJECT_ROOT / 'runs/deeplab' / relative).parent
