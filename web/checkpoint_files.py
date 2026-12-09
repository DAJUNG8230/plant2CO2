"""Check required local files without importing Torch or loading checkpoints."""
from pathlib import Path
from zipfile import BadZipFile, ZipFile


def checkpoint_complete(path, model_name):
    path = Path(path)
    if path.is_dir():
        if model_name != 'segformer':
            return False
        config = (path / 'config.json').is_file()
        formal = (path / 'model/best.pt').is_file() and (path / 'model/best.pt').stat().st_size > 0
        huggingface = (path / 'preprocessor_config.json').is_file() and any(
            (path / name).is_file() and (path / name).stat().st_size > 0
            for name in ('model.safetensors', 'pytorch_model.bin'))
        return config and (formal or huggingface)
    if not path.is_file() or not path.stat().st_size:
        return False
    if path.suffix.lower() == '.zip':
        try:
            with ZipFile(path) as archive:
                required = ('BEST_THIS_RUN_unet_resnet50_stage4_finetune50.pth',) if model_name == 'unet' else (
                    'SegFormer_B0_Full_FLAIR_Web_Integration/config.json',
                    'SegFormer_B0_Full_FLAIR_Web_Integration/model/best.pt') if model_name == 'segformer' else ()
                return bool(required) and all(archive.getinfo(name).file_size > 0 for name in required)
        except (OSError, BadZipFile, KeyError):
            return False
    return model_name != 'segformer' and path.suffix.lower() in {'.pth', '.pt', '.ckpt'}
