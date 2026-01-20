"""
Brain Tumor Detection Package
Deep learning system for detecting brain tumors in MRI images
"""

__version__ = "1.0.0"
__author__ = "Your Name"
__description__ = "End-to-end brain tumor detection using transfer learning and Grad-CAM explainability"

from .data_loader import BrainTumorDataLoader, create_dummy_dataset
from .model_builder import create_model, TransferLearningModel, SimpleCNNModel
from .train import TrainingPipeline, MetricsCallback
from .evaluate import ModelEvaluator, TrainingVisualizer
from .grad_cam import GradCAM, GradCAMVisualizer

__all__ = [
    'BrainTumorDataLoader',
    'create_dummy_dataset',
    'create_model',
    'TransferLearningModel',
    'SimpleCNNModel',
    'TrainingPipeline',
    'MetricsCallback',
    'ModelEvaluator',
    'TrainingVisualizer',
    'GradCAM',
    'GradCAMVisualizer'
]
