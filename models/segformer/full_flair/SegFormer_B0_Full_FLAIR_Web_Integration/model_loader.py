"""Standalone backend API. No training/data paths and no network downloads."""
from inference import SegFormerPredictor, load_model, predict_image

__all__ = ['SegFormerPredictor', 'load_model', 'predict_image']
