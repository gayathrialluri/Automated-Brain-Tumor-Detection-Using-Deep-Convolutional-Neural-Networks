"""
Configuration file for Brain Tumor Detection Project
"""

# ============================================================================
# DATA CONFIGURATION
# ============================================================================

DATA_CONFIG = {
    'image_size': (224, 224),
    'channels': 3,
    'train_split': 0.70,
    'val_split': 0.15,
    'test_split': 0.15,
    'normalize': True,
}

# ============================================================================
# MODEL CONFIGURATION
# ============================================================================

MODEL_CONFIG = {
    'model_type': 'transfer',  # 'transfer' or 'custom'
    'base_model': 'VGG16',  # 'VGG16' or 'InceptionV3'
    'num_classes': 2,  # Binary classification
    'freeze_base': True,
    'dense_units': 512,
    'dropout_rate': 0.5,
    'input_shape': (224, 224, 3),
}

# ============================================================================
# TRAINING CONFIGURATION
# ============================================================================

TRAINING_CONFIG = {
    'optimizer': 'Adam',
    'learning_rate': 0.001,
    'loss_function': 'binary_crossentropy',
    'metrics': ['accuracy'],
    'epochs': 50,
    'batch_size': 32,
    'validation_split': 0.15,
    'early_stopping_patience': 10,
    'reduce_lr_patience': 5,
    'reduce_lr_factor': 0.5,
}

# ============================================================================
# AUGMENTATION CONFIGURATION
# ============================================================================

AUGMENTATION_CONFIG = {
    'rotation_range': 20,
    'width_shift_range': 0.2,
    'height_shift_range': 0.2,
    'horizontal_flip': True,
    'zoom_range': 0.2,
    'fill_mode': 'nearest',
}

# ============================================================================
# EVALUATION CONFIGURATION
# ============================================================================

EVALUATION_CONFIG = {
    'classification_threshold': 0.5,
    'confusion_matrix_normalize': True,
    'plot_sample_predictions': True,
    'num_sample_predictions': 9,
}

# ============================================================================
# GRAD-CAM CONFIGURATION
# ============================================================================

GRADCAM_CONFIG = {
    'layer_name': None,  # Auto-detect last conv layer if None
    'use_guided_backprop': False,
    'overlay_alpha': 0.5,
    'colormap': 'jet',
}

# ============================================================================
# PATHS CONFIGURATION
# ============================================================================

PATHS_CONFIG = {
    'data_dir': 'data',
    'tumor_dir': 'data/tumor',
    'no_tumor_dir': 'data/no_tumor',
    'models_dir': 'models',
    'output_dir': 'outputs',
    'logs_dir': 'outputs/logs',
    'best_model_path': 'models/best_model.h5',
}

# ============================================================================
# DUMMY DATA CONFIGURATION (FOR TESTING)
# ============================================================================

DUMMY_DATA_CONFIG = {
    'num_samples_per_class': 100,
    'image_size': (224, 224),
    'tumor_circle_radius_range': (20, 50),
    'background_intensity_range': (50, 150),
    'tumor_intensity_range': (150, 255),
}

# ============================================================================
# STREAMLIT CONFIGURATION
# ============================================================================

STREAMLIT_CONFIG = {
    'page_title': 'Brain Tumor Detection',
    'page_icon': '🧠',
    'layout': 'wide',
    'initial_sidebar_state': 'expanded',
}

# ============================================================================
# LOGGING CONFIGURATION
# ============================================================================

LOGGING_CONFIG = {
    'level': 'INFO',
    'format': '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    'handlers': ['console', 'file'],
}

# ============================================================================
# DEVICE CONFIGURATION
# ============================================================================

DEVICE_CONFIG = {
    'gpu_devices': -1,  # -1 for auto-detect, 0 for CPU, or GPU device id
    'mixed_precision': False,  # Use mixed precision training
    'distributed': False,  # Multi-GPU training
}


if __name__ == '__main__':
    print("Configuration loaded successfully!")
    print("\nActive Configuration:")
    print(f"  Base Model: {MODEL_CONFIG['base_model']}")
    print(f"  Image Size: {DATA_CONFIG['image_size']}")
    print(f"  Learning Rate: {TRAINING_CONFIG['learning_rate']}")
    print(f"  Batch Size: {TRAINING_CONFIG['batch_size']}")
    print(f"  Epochs: {TRAINING_CONFIG['epochs']}")
