"""
Evaluate the trained model
"""

import os
import sys
import logging
import numpy as np
import tensorflow as tf

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from data_loader import BrainTumorDataLoader, create_dummy_dataset
from evaluate import ModelEvaluator, TrainingVisualizer

def main():
    """Evaluate the best model"""
    
    # Setup paths
    output_dir = 'outputs'
    model_path = os.path.join(output_dir, 'VGG16_best_model.h5')
    
    if not os.path.exists(model_path):
        logger.error(f"Model not found at {model_path}")
        return
    
    logger.info(f"Loading model from {model_path}")
    model = tf.keras.models.load_model(model_path)
    
    # Load dummy data
    logger.info("Loading data...")
    data_loader = BrainTumorDataLoader(img_size=224)
    
    # Create dummy dataset if doesn't exist
    if not os.path.exists('data/tumor') or len(os.listdir('data/tumor')) == 0:
        create_dummy_dataset('data', num_images_per_class=100, img_size=224)
    
    # Load dataset
    dataset = data_loader.prepare_dataset('data/tumor', 'data/no_tumor')
    X_train = dataset['X_train']
    X_test = dataset['X_test']
    y_test = dataset['y_test']
    
    # Convert to 3-channel
    X_test = data_loader.convert_to_3channel(X_test)
    
    # Evaluate model
    logger.info("\n[4/5] MODEL EVALUATION")
    logger.info("-" * 80)
    
    evaluator = ModelEvaluator(model)
    results = evaluator.evaluate(X_test, y_test)
    metrics = results
    
    logger.info(f"Accuracy: {results['accuracy']:.4f}")
    logger.info(f"Precision: {results['precision']:.4f}")
    logger.info(f"Recall: {results['recall']:.4f}")
    logger.info(f"F1-Score: {results['f1_score']:.4f}")
    logger.info(f"ROC-AUC: {results['roc_auc']:.4f}")
    
    # Visualizations
    logger.info("\n[5/5] VISUALIZATION")
    logger.info("-" * 80)
    
    visualizer = TrainingVisualizer(output_dir=output_dir)
    
    # Get confusion matrix
    from sklearn.metrics import confusion_matrix
    cf_matrix = confusion_matrix(results['y_test'], results['y_pred'])
    
    # Plot confusion matrix (from evaluator)
    evaluator.plot_confusion_matrix(normalize=True, save=True)
    
    # Plot ROC curve (from evaluator)
    evaluator.plot_roc_curve(save=True)
    
    # Plot sample predictions
    visualizer.plot_sample_predictions(X_test, results['y_test'], model, num_samples=9, save=True)
    
    # Save metrics
    import json
    metrics_file = os.path.join(output_dir, 'metrics.json')
    # Convert numpy types to Python types for JSON serialization
    metrics_to_save = {k: float(v) if isinstance(v, (np.floating, np.integer)) else v 
                       for k, v in metrics.items() if not isinstance(v, np.ndarray)}
    with open(metrics_file, 'w') as f:
        json.dump(metrics_to_save, f, indent=4)
    logger.info(f"Metrics saved to {metrics_file}")
    
    logger.info("\n" + "=" * 80)
    logger.info("EVALUATION COMPLETE")
    logger.info("=" * 80)
    logger.info(f"\nOutput files saved to: {output_dir}/")

if __name__ == '__main__':
    main()
