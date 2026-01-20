"""
Training Pipeline for Brain Tumor Detection Model
Handles model training, validation, and checkpointing
"""

import os
import numpy as np
import json
from datetime import datetime
import tensorflow as tf
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ModelCheckpoint,
    ReduceLROnPlateau,
    TensorBoard,
    Callback
)
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class MetricsCallback(Callback):
    """
    Custom callback to compute and log additional metrics
    """
    
    def __init__(self, val_data, val_labels, output_dir='outputs'):
        """
        Initialize metrics callback
        
        Args:
            val_data: Validation images
            val_labels: Validation labels
            output_dir: Output directory for metrics
        """
        super().__init__()
        self.val_data = val_data
        self.val_labels = val_labels
        self.output_dir = output_dir
        self.metrics_history = {
            'epoch': [],
            'val_precision': [],
            'val_recall': [],
            'val_f1': []
        }
    
    def on_epoch_end(self, epoch, logs=None):
        """
        Called at the end of each epoch
        
        Args:
            epoch: Epoch number
            logs: Training logs
        """
        # Get predictions
        predictions = self.model.predict(self.val_data, verbose=0)
        # For categorical output, get the class with highest probability
        predictions = np.argmax(predictions, axis=1)
        
        # Calculate metrics
        precision = precision_score(self.val_labels, predictions, zero_division=0)
        recall = recall_score(self.val_labels, predictions, zero_division=0)
        f1 = f1_score(self.val_labels, predictions, zero_division=0)
        
        # Store metrics
        self.metrics_history['epoch'].append(epoch + 1)
        self.metrics_history['val_precision'].append(float(precision))
        self.metrics_history['val_recall'].append(float(recall))
        self.metrics_history['val_f1'].append(float(f1))
        
        logger.info(f"Epoch {epoch + 1} - Precision: {precision:.4f}, Recall: {recall:.4f}, F1: {f1:.4f}")
        
        # Save metrics
        metrics_path = os.path.join(self.output_dir, 'metrics_history.json')
        os.makedirs(self.output_dir, exist_ok=True)
        with open(metrics_path, 'w') as f:
            json.dump(self.metrics_history, f, indent=4)


class TrainingPipeline:
    """
    Training pipeline for brain tumor detection model
    """
    
    def __init__(self, model, model_name='VGG16', output_dir='outputs'):
        """
        Initialize training pipeline
        
        Args:
            model: Keras model
            model_name: Name of the model
            output_dir: Directory to save outputs
        """
        self.model = model
        self.model_name = model_name
        self.output_dir = output_dir
        self.history = None
        self.best_epoch = None
        
        os.makedirs(output_dir, exist_ok=True)
    
    def get_callbacks(self, val_data=None, val_labels=None):
        """
        Get training callbacks
        
        Args:
            val_data: Validation images (for metrics callback)
            val_labels: Validation labels (for metrics callback)
            
        Returns:
            list: List of callbacks
        """
        callbacks = []
        
        # Early stopping
        early_stop = EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True,
            verbose=1
        )
        callbacks.append(early_stop)
        
        # Model checkpoint
        checkpoint_path = os.path.join(self.output_dir, f'{self.model_name}_best_model.h5')
        checkpoint = ModelCheckpoint(
            checkpoint_path,
            monitor='val_accuracy',
            save_best_only=True,
            verbose=1,
            mode='max'
        )
        callbacks.append(checkpoint)
        
        # Reduce learning rate on plateau
        reduce_lr = ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-6,
            verbose=1
        )
        callbacks.append(reduce_lr)
        
        # TensorBoard
        log_dir = os.path.join(self.output_dir, 'logs', datetime.now().strftime('%Y%m%d_%H%M%S'))
        tensorboard = TensorBoard(log_dir=log_dir, histogram_freq=1)
        callbacks.append(tensorboard)
        
        # Note: Custom metrics callback disabled due to label encoding issues
        # The built-in accuracy metric is sufficient for training monitoring
        
        return callbacks
    
    def train(self, X_train, y_train, X_val, y_val, epochs=50, batch_size=32, y_val_labels=None):
        """
        Train the model
        
        Args:
            X_train: Training images
            y_train: Training labels
            X_val: Validation images
            y_val: Validation labels (one-hot encoded for model training)
            epochs: Number of epochs
            batch_size: Batch size
            y_val_labels: Original validation labels for metrics callback (optional)
            
        Returns:
            dict: Training history
        """
        logger.info("Starting training...")
        logger.info(f"Training set size: {len(X_train)}, Validation set size: {len(X_val)}")
        
        # Use original labels for metrics callback if provided
        labels_for_callback = y_val_labels if y_val_labels is not None else y_val
        callbacks = self.get_callbacks(X_val, labels_for_callback)
        
        self.history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1
        )
        
        logger.info("Training completed")
        
        # Find best epoch
        best_epoch_idx = np.argmin(self.history.history['val_loss'])
        self.best_epoch = best_epoch_idx + 1
        logger.info(f"Best validation loss at epoch {self.best_epoch}")
        
        return self.history.history
    
    def get_training_history(self):
        """Get training history"""
        return self.history.history if self.history else None
    
    def save_training_summary(self):
        """Save training summary to file"""
        if self.history is None:
            logger.warning("No training history to save")
            return
        
        summary = {
            'model_name': self.model_name,
            'best_epoch': self.best_epoch,
            'final_train_loss': float(self.history.history['loss'][-1]),
            'final_val_loss': float(self.history.history['val_loss'][-1]),
            'final_train_accuracy': float(self.history.history['accuracy'][-1]),
            'final_val_accuracy': float(self.history.history['val_accuracy'][-1]),
            'best_val_loss': float(np.min(self.history.history['val_loss'])),
            'best_val_accuracy': float(np.max(self.history.history['val_accuracy'])),
        }
        
        summary_path = os.path.join(self.output_dir, 'training_summary.json')
        with open(summary_path, 'w') as f:
            json.dump(summary, f, indent=4)
        
        logger.info(f"Training summary saved to {summary_path}")
        
        return summary
    
    @staticmethod
    def load_saved_model(model_path):
        """
        Load a saved model
        
        Args:
            model_path (str): Path to saved model
            
        Returns:
            keras.Model: Loaded model
        """
        try:
            model = tf.keras.models.load_model(model_path)
            logger.info(f"Model loaded from {model_path}")
            return model
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            return None


def fine_tune_model(model, X_train, y_train, X_val, y_val, 
                   epochs=20, batch_size=32, learning_rate=1e-4, output_dir='outputs'):
    """
    Fine-tune a pre-trained model
    
    Args:
        model: Pre-trained model
        X_train: Training images
        y_train: Training labels
        X_val: Validation images
        y_val: Validation labels
        epochs: Number of epochs for fine-tuning
        batch_size: Batch size
        learning_rate: Learning rate for fine-tuning
        output_dir: Output directory
        
    Returns:
        history: Training history
    """
    logger.info("Starting fine-tuning...")
    
    # Unfreeze top layers
    for layer in model.layers[:-5]:
        layer.trainable = False
    
    for layer in model.layers[-5:]:
        layer.trainable = True
    
    # Recompile with lower learning rate
    from tensorflow.keras.optimizers import Adam
    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    
    # Train
    pipeline = TrainingPipeline(model, model_name='finetuned_model', output_dir=output_dir)
    history = pipeline.train(X_train, y_train, X_val, y_val, epochs=epochs, batch_size=batch_size)
    
    return history
