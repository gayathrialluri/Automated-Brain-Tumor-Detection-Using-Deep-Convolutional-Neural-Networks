"""
Evaluation and Visualization Module for Brain Tumor Detection
Includes confusion matrix, ROC-AUC, and training curves
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    roc_curve,
    auc,
    roc_auc_score,
    precision_recall_curve,
    f1_score
)
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ModelEvaluator:
    """
    Evaluator for brain tumor detection model
    """
    
    def __init__(self, model, output_dir='outputs'):
        """
        Initialize evaluator
        
        Args:
            model: Trained Keras model
            output_dir: Directory to save outputs
        """
        self.model = model
        self.output_dir = output_dir
        self.results = {}
        
        os.makedirs(output_dir, exist_ok=True)
    
    def evaluate(self, X_test, y_test, threshold=0.5):
        """
        Evaluate model on test set
        
        Args:
            X_test: Test images
            y_test: Test labels
            threshold: Classification threshold
            
        Returns:
            dict: Evaluation results
        """
        logger.info("Evaluating model...")
        
        # Get predictions
        y_pred_proba = self.model.predict(X_test, verbose=0)
        
        # Handle 2-class softmax output
        if len(y_pred_proba.shape) == 2 and y_pred_proba.shape[1] == 2:
            # Take class 1 probability for binary classification
            y_pred_proba_binary = y_pred_proba[:, 1]
            y_pred = (y_pred_proba_binary > threshold).astype(int)
        else:
            # Original binary output case
            y_pred = (y_pred_proba > threshold).astype(int).flatten()
            y_pred_proba_binary = y_pred_proba.flatten()
        
        y_test_flat = y_test.flatten()
        
        # Calculate metrics
        accuracy = np.mean(y_pred == y_test_flat)
        
        from sklearn.metrics import precision_score, recall_score
        precision = precision_score(y_test_flat, y_pred, zero_division=0)
        recall = recall_score(y_test_flat, y_pred, zero_division=0)
        f1 = f1_score(y_test_flat, y_pred, zero_division=0)
        
        # ROC-AUC
        roc_auc = roc_auc_score(y_test_flat, y_pred_proba_binary)
        
        self.results = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'roc_auc': roc_auc,
            'y_test': y_test_flat,
            'y_pred': y_pred,
            'y_pred_proba': y_pred_proba_binary
        }
        
        logger.info(f"Accuracy: {accuracy:.4f}")
        logger.info(f"Precision: {precision:.4f}")
        logger.info(f"Recall: {recall:.4f}")
        logger.info(f"F1-Score: {f1:.4f}")
        logger.info(f"ROC-AUC: {roc_auc:.4f}")
        
        return self.results
    
    def get_classification_report(self):
        """Get detailed classification report"""
        if not self.results:
            logger.warning("No evaluation results. Run evaluate() first.")
            return None
        
        report = classification_report(
            self.results['y_test'],
            self.results['y_pred'],
            target_names=['No Tumor', 'Tumor'],
            digits=4
        )
        
        logger.info("\nClassification Report:")
        logger.info(report)
        
        return report
    
    def plot_confusion_matrix(self, normalize=True, save=True):
        """
        Plot and save confusion matrix
        
        Args:
            normalize (bool): Whether to normalize
            save (bool): Whether to save figure
            
        Returns:
            np.ndarray: Confusion matrix
        """
        if not self.results:
            logger.warning("No evaluation results. Run evaluate() first.")
            return None
        
        cm = confusion_matrix(self.results['y_test'], self.results['y_pred'])
        
        if normalize:
            cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='.2f' if normalize else 'd', 
                   cmap='Blues', xticklabels=['No Tumor', 'Tumor'],
                   yticklabels=['No Tumor', 'Tumor'])
        plt.title('Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        
        if save:
            path = os.path.join(self.output_dir, 'confusion_matrix.png')
            plt.savefig(path, dpi=300, bbox_inches='tight')
            logger.info(f"Confusion matrix saved to {path}")
        
        plt.close()
        return cm
    
    def plot_roc_curve(self, save=True):
        """
        Plot and save ROC curve
        
        Args:
            save (bool): Whether to save figure
        """
        if not self.results:
            logger.warning("No evaluation results. Run evaluate() first.")
            return
        
        fpr, tpr, thresholds = roc_curve(self.results['y_test'], self.results['y_pred_proba'])
        roc_auc = auc(fpr, tpr)
        
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.2f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random Classifier')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('Receiver Operating Characteristic (ROC) Curve')
        plt.legend(loc="lower right")
        plt.grid(alpha=0.3)
        
        if save:
            path = os.path.join(self.output_dir, 'roc_curve.png')
            plt.savefig(path, dpi=300, bbox_inches='tight')
            logger.info(f"ROC curve saved to {path}")
        
        plt.close()
    
    def plot_precision_recall_curve(self, save=True):
        """
        Plot and save precision-recall curve
        
        Args:
            save (bool): Whether to save figure
        """
        if not self.results:
            logger.warning("No evaluation results. Run evaluate() first.")
            return
        
        precision, recall, _ = precision_recall_curve(self.results['y_test'], 
                                                      self.results['y_pred_proba'])
        
        plt.figure(figsize=(8, 6))
        plt.plot(recall, precision, color='purple', lw=2)
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title('Precision-Recall Curve')
        plt.grid(alpha=0.3)
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        
        if save:
            path = os.path.join(self.output_dir, 'precision_recall_curve.png')
            plt.savefig(path, dpi=300, bbox_inches='tight')
            logger.info(f"Precision-recall curve saved to {path}")
        
        plt.close()


class TrainingVisualizer:
    """
    Visualizer for training metrics
    """
    
    def __init__(self, output_dir='outputs'):
        """
        Initialize visualizer
        
        Args:
            output_dir: Directory to save outputs
        """
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
    
    def plot_training_curves(self, history, save=True):
        """
        Plot training and validation loss and accuracy
        
        Args:
            history (dict): Training history from Keras
            save (bool): Whether to save figure
        """
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # Loss
        axes[0, 0].plot(history.get('loss', []), label='Training Loss')
        axes[0, 0].plot(history.get('val_loss', []), label='Validation Loss')
        axes[0, 0].set_title('Model Loss')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].legend()
        axes[0, 0].grid(alpha=0.3)
        
        # Accuracy
        axes[0, 1].plot(history.get('accuracy', []), label='Training Accuracy')
        axes[0, 1].plot(history.get('val_accuracy', []), label='Validation Accuracy')
        axes[0, 1].set_title('Model Accuracy')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Accuracy')
        axes[0, 1].legend()
        axes[0, 1].grid(alpha=0.3)
        
        # Additional metrics if available
        if 'val_precision' in history:
            axes[1, 0].plot(history.get('val_precision', []), label='Validation Precision')
            axes[1, 0].plot(history.get('val_recall', []), label='Validation Recall')
            axes[1, 0].set_title('Precision and Recall')
            axes[1, 0].set_xlabel('Epoch')
            axes[1, 0].set_ylabel('Score')
            axes[1, 0].legend()
            axes[1, 0].grid(alpha=0.3)
        
        if 'val_f1' in history:
            axes[1, 1].plot(history.get('val_f1', []), label='Validation F1-Score', color='green')
            axes[1, 1].set_title('F1-Score')
            axes[1, 1].set_xlabel('Epoch')
            axes[1, 1].set_ylabel('F1-Score')
            axes[1, 1].legend()
            axes[1, 1].grid(alpha=0.3)
        
        plt.tight_layout()
        
        if save:
            path = os.path.join(self.output_dir, 'training_curves.png')
            plt.savefig(path, dpi=300, bbox_inches='tight')
            logger.info(f"Training curves saved to {path}")
        
        plt.close()
    
    def plot_sample_predictions(self, X_test, y_test, model, num_samples=9, save=True):
        """
        Plot sample predictions
        
        Args:
            X_test: Test images
            y_test: Test labels
            model: Trained model
            num_samples: Number of samples to display
            save: Whether to save figure
        """
        predictions = model.predict(X_test, verbose=0)
        
        n_cols = 3
        n_rows = num_samples // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(12, 4 * n_rows))
        axes = axes.flatten() if num_samples > 1 else [axes]
        
        for idx in range(num_samples):
            if idx < len(X_test):
                ax = axes[idx]
                
                # Plot image (grayscale)
                img = X_test[idx]
                if img.shape[-1] == 3:  # RGB
                    img = img[:, :, 0]  # Use first channel
                
                ax.imshow(img, cmap='gray')
                
                true_label = y_test[idx]
                pred_prob = predictions[idx][0]
                pred_label = 1 if pred_prob > 0.5 else 0
                
                true_text = 'Tumor' if true_label == 1 else 'No Tumor'
                pred_text = 'Tumor' if pred_label == 1 else 'No Tumor'
                conf = pred_prob if pred_label == 1 else (1 - pred_prob)
                
                color = 'green' if true_label == pred_label else 'red'
                ax.set_title(f'True: {true_text}\nPred: {pred_text} ({conf:.2%})', color=color)
                ax.axis('off')
        
        plt.tight_layout()
        
        if save:
            path = os.path.join(self.output_dir, 'sample_predictions.png')
            plt.savefig(path, dpi=300, bbox_inches='tight')
            logger.info(f"Sample predictions saved to {path}")
        
        plt.close()
    
    @staticmethod
    def plot_class_distribution(y_train, y_val, y_test, output_dir='outputs'):
        """
        Plot class distribution across splits
        
        Args:
            y_train: Training labels
            y_val: Validation labels
            y_test: Test labels
            output_dir: Directory to save output
        """
        fig, axes = plt.subplots(1, 3, figsize=(14, 4))
        
        splits = [y_train, y_val, y_test]
        titles = ['Training Set', 'Validation Set', 'Test Set']
        
        for ax, y, title in zip(axes, splits, titles):
            unique, counts = np.unique(y, return_counts=True)
            labels = ['No Tumor', 'Tumor']
            ax.bar(labels, [counts[0] if 0 in unique else 0, 
                           counts[1] if 1 in unique else 0], color=['skyblue', 'salmon'])
            ax.set_title(title)
            ax.set_ylabel('Count')
            ax.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        path = os.path.join(output_dir, 'class_distribution.png')
        plt.savefig(path, dpi=300, bbox_inches='tight')
        logger.info(f"Class distribution saved to {path}")
        plt.close()
