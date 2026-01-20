"""
Model Building Module for Brain Tumor Detection
Implements transfer learning with various pre-trained architectures
"""

import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import VGG16, InceptionV3
from tensorflow.keras.optimizers import Adam
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TransferLearningModel:
    """
    Transfer learning model builder for brain tumor detection
    """
    
    def __init__(self, model_name='VGG16', num_classes=2, input_shape=(224, 224, 3)):
        """
        Initialize the model builder
        
        Args:
            model_name (str): Pre-trained model to use ('VGG16', 'InceptionV3')
            num_classes (int): Number of output classes
            input_shape (tuple): Input image shape
        """
        self.model_name = model_name
        self.num_classes = num_classes
        self.input_shape = input_shape
        self.model = None
        
    def build_model(self, freeze_base=True, num_dense_units=512, dropout_rate=0.5):
        """
        Build transfer learning model
        
        Args:
            freeze_base (bool): Whether to freeze base model weights
            num_dense_units (int): Number of units in dense layers
            dropout_rate (float): Dropout rate for regularization
            
        Returns:
            keras.Model: Compiled model
        """
        logger.info(f"Building {self.model_name} model with transfer learning...")
        
        # Load pre-trained base model
        if self.model_name == 'VGG16':
            base_model = VGG16(
                weights='imagenet',
                include_top=False,
                input_shape=self.input_shape
            )
            logger.info("VGG16 base model loaded")
        
        elif self.model_name == 'InceptionV3':
            base_model = InceptionV3(
                weights='imagenet',
                include_top=False,
                input_shape=self.input_shape
            )
            logger.info("InceptionV3 base model loaded")
        
        else:
            raise ValueError(f"Unknown model: {self.model_name}")
        
        # Freeze base model layers
        if freeze_base:
            for layer in base_model.layers:
                layer.trainable = False
            logger.info(f"Froze {len(base_model.layers)} base model layers")
        
        # Build custom model on top of base
        model = models.Sequential([
            # Input layer
            layers.Input(shape=self.input_shape),
            
            # Base model
            base_model,
            
            # Global average pooling
            layers.GlobalAveragePooling2D(),
            
            # Batch normalization
            layers.BatchNormalization(),
            
            # Dense layers with dropout
            layers.Dense(num_dense_units, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(dropout_rate),
            
            layers.Dense(num_dense_units // 2, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(dropout_rate),
            
            # Output layer
            layers.Dense(self.num_classes, activation='softmax' if self.num_classes > 2 else 'sigmoid')
        ])
        
        self.model = model
        logger.info("Model architecture built successfully")
        
        return model
    
    def compile_model(self, learning_rate=0.001):
        """
        Compile the model
        
        Args:
            learning_rate (float): Learning rate for Adam optimizer
        """
        if self.model is None:
            raise ValueError("Model not built yet. Call build_model() first.")
        
        optimizer = Adam(learning_rate=learning_rate)
        
        loss = 'categorical_crossentropy' if self.num_classes > 2 else 'binary_crossentropy'
        
        self.model.compile(
            optimizer=optimizer,
            loss=loss,
            metrics=['accuracy']
        )
        
        logger.info(f"Model compiled with {self.model_name} optimizer (lr={learning_rate})")
    
    def unfreeze_layers(self, num_layers_to_unfreeze=50):
        """
        Unfreeze top layers for fine-tuning
        
        Args:
            num_layers_to_unfreeze (int): Number of top layers to unfreeze
        """
        if self.model is None:
            raise ValueError("Model not built yet.")
        
        # Get base model from the sequential model
        base_model = self.model.layers[1]
        
        # Unfreeze top layers
        for layer in base_model.layers[-num_layers_to_unfreeze:]:
            layer.trainable = True
        
        logger.info(f"Unfroze top {num_layers_to_unfreeze} layers for fine-tuning")
    
    def get_model(self):
        """Get the built model"""
        return self.model
    
    def get_model_summary(self):
        """Print model summary"""
        if self.model is None:
            raise ValueError("Model not built yet.")
        return self.model.summary()


class SimpleCNNModel:
    """
    Custom CNN model for brain tumor detection
    """
    
    def __init__(self, num_classes=2, input_shape=(224, 224, 3)):
        """
        Initialize simple CNN model
        
        Args:
            num_classes (int): Number of output classes
            input_shape (tuple): Input image shape
        """
        self.num_classes = num_classes
        self.input_shape = input_shape
        self.model = None
    
    def build_model(self):
        """
        Build custom CNN model
        
        Returns:
            keras.Model: Compiled model
        """
        logger.info("Building custom CNN model...")
        
        model = models.Sequential([
            # Block 1
            layers.Input(shape=self.input_shape),
            layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Block 2
            layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Block 3
            layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Block 4
            layers.Conv2D(256, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.Conv2D(256, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Global pooling and dense layers
            layers.GlobalAveragePooling2D(),
            layers.Dense(512, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            layers.Dense(256, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            layers.Dense(self.num_classes, activation='sigmoid' if self.num_classes == 2 else 'softmax')
        ])
        
        self.model = model
        logger.info("Custom CNN model built successfully")
        
        return model
    
    def compile_model(self, learning_rate=0.001):
        """
        Compile the model
        
        Args:
            learning_rate (float): Learning rate for Adam optimizer
        """
        if self.model is None:
            raise ValueError("Model not built yet. Call build_model() first.")
        
        optimizer = Adam(learning_rate=learning_rate)
        loss = 'binary_crossentropy' if self.num_classes == 2 else 'categorical_crossentropy'
        
        self.model.compile(
            optimizer=optimizer,
            loss=loss,
            metrics=['accuracy']
        )
        
        logger.info(f"Model compiled with custom optimizer (lr={learning_rate})")
    
    def get_model(self):
        """Get the built model"""
        return self.model


def create_model(model_type='transfer', model_name='VGG16', 
                num_classes=2, input_shape=(224, 224, 3),
                freeze_base=True, learning_rate=0.001):
    """
    Factory function to create and compile a model
    
    Args:
        model_type (str): 'transfer' or 'custom'
        model_name (str): Pre-trained model name (for transfer learning)
        num_classes (int): Number of classes
        input_shape (tuple): Input shape
        freeze_base (bool): Whether to freeze base model
        learning_rate (float): Learning rate
        
    Returns:
        keras.Model: Compiled model
    """
    if model_type == 'transfer':
        model_builder = TransferLearningModel(model_name, num_classes, input_shape)
        model_builder.build_model(freeze_base=freeze_base)
        model_builder.compile_model(learning_rate=learning_rate)
    
    elif model_type == 'custom':
        model_builder = SimpleCNNModel(num_classes, input_shape)
        model_builder.build_model()
        model_builder.compile_model(learning_rate=learning_rate)
    
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    
    return model_builder.get_model()
