"""
Main Training Script for Brain Tumor Detection Model
Orchestrates data loading, model building, training, and evaluation
"""

import os
import sys
import argparse
import logging
import numpy as np
import tensorflow as tf

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from data_loader import BrainTumorDataLoader, create_dummy_dataset
from model_builder import create_model, TransferLearningModel
from train import TrainingPipeline, fine_tune_model
from evaluate import ModelEvaluator, TrainingVisualizer


def main(args):
    """
    Main training pipeline
    
    Args:
        args: Command line arguments
    """
    logger.info("=" * 80)
    logger.info("Brain Tumor Detection - Training Pipeline")
    logger.info("=" * 80)
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # ========== DATA LOADING ==========
    logger.info("\n[1/5] DATA LOADING AND PREPROCESSING")
    logger.info("-" * 80)
    
    # Create dummy dataset if needed
    if args.create_dummy_data:
        logger.info("Creating dummy dataset for demonstration...")
        create_dummy_dataset(
            args.data_dir,
            num_samples_per_class=args.dummy_samples,
            img_size=(224, 224)
        )
    
    # Load data
    data_loader = BrainTumorDataLoader(
        img_size=(224, 224),
        validation_split=0.15,
        test_split=0.15
    )
    
    tumor_dir = os.path.join(args.data_dir, 'tumor')
    no_tumor_dir = os.path.join(args.data_dir, 'no_tumor')
    
    dataset = data_loader.prepare_dataset(tumor_dir, no_tumor_dir)
    
    X_train, y_train = dataset['X_train'], dataset['y_train']
    X_val, y_val = dataset['X_val'], dataset['y_val']
    X_test, y_test = dataset['X_test'], dataset['y_test']
    
    # Convert to 3-channel
    X_train = data_loader.convert_to_3channel(X_train)
    X_val = data_loader.convert_to_3channel(X_val)
    X_test = data_loader.convert_to_3channel(X_test)
    
    # Keep original labels for validation and evaluation
    y_val_labels = y_val
    y_test_labels = y_test
    
    # One-hot encode labels
    y_train = tf.keras.utils.to_categorical(y_train, 2)
    y_val = tf.keras.utils.to_categorical(y_val, 2)
    y_test = tf.keras.utils.to_categorical(y_test, 2)
    
    logger.info(f"Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")
    
    # Visualize class distribution
    TrainingVisualizer.plot_class_distribution(y_train, y_val, y_test, args.output_dir)
    
    # ========== MODEL BUILDING ==========
    logger.info("\n[2/5] MODEL BUILDING")
    logger.info("-" * 80)
    
    model = create_model(
        model_type=args.model_type,
        model_name=args.base_model,
        num_classes=2,
        input_shape=(224, 224, 3),
        freeze_base=True,
        learning_rate=args.learning_rate
    )
    
    logger.info(f"Model: {args.base_model}")
    logger.info(f"Model parameters: {model.count_params():,}")
    
    # ========== TRAINING ==========
    logger.info("\n[3/5] MODEL TRAINING")
    logger.info("-" * 80)
    
    pipeline = TrainingPipeline(model, model_name=args.base_model, output_dir=args.output_dir)
    
    history = pipeline.train(
        X_train, y_train,
        X_val, y_val,
        epochs=args.epochs,
        batch_size=args.batch_size,
        y_val_labels=y_val_labels
    )
    
    # Save training summary
    pipeline.save_training_summary()
    
    # ========== EVALUATION ==========
    logger.info("\n[4/5] MODEL EVALUATION")
    logger.info("-" * 80)
    
    evaluator = ModelEvaluator(model, output_dir=args.output_dir)
    results = evaluator.evaluate(X_test, y_test_labels)
    
    # Get classification report
    report = evaluator.get_classification_report()
    
    # Generate visualizations
    logger.info("Generating evaluation visualizations...")
    evaluator.plot_confusion_matrix(normalize=True, save=True)
    evaluator.plot_roc_curve(save=True)
    evaluator.plot_precision_recall_curve(save=True)
    
    # ========== VISUALIZATION ==========
    logger.info("\n[5/5] VISUALIZATIONS")
    logger.info("-" * 80)
    
    visualizer = TrainingVisualizer(output_dir=args.output_dir)
    
    # Training curves
    visualizer.plot_training_curves(history, save=True)
    
    # Sample predictions
    visualizer.plot_sample_predictions(X_test, y_test_labels, model, num_samples=9, save=True)
    
    # ========== MODEL SAVING ==========
    logger.info("\n[6/6] SAVING MODEL")
    logger.info("-" * 80)
    
    model_save_path = os.path.join(args.models_dir, f'{args.base_model}_model.h5')
    os.makedirs(args.models_dir, exist_ok=True)
    model.save(model_save_path)
    logger.info(f"Model saved to {model_save_path}")
    
    # Also save as best model
    best_model_path = os.path.join(args.models_dir, 'best_model.h5')
    model.save(best_model_path)
    logger.info(f"Model also saved as {best_model_path}")
    
    # ========== SUMMARY ==========
    logger.info("\n" + "=" * 80)
    logger.info("TRAINING SUMMARY")
    logger.info("=" * 80)
    
    logger.info(f"Test Accuracy:  {results['accuracy']:.4f}")
    logger.info(f"Test Precision: {results['precision']:.4f}")
    logger.info(f"Test Recall:    {results['recall']:.4f}")
    logger.info(f"Test F1-Score:  {results['f1_score']:.4f}")
    logger.info(f"Test ROC-AUC:   {results['roc_auc']:.4f}")
    
    logger.info(f"\nAll outputs saved to: {os.path.abspath(args.output_dir)}")
    logger.info(f"Model saved to: {os.path.abspath(model_save_path)}")
    
    logger.info("\n" + "=" * 80)
    logger.info("Training completed successfully!")
    logger.info("=" * 80)


def parse_arguments():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(
        description='Brain Tumor Detection - Training Pipeline',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Train with default settings
  python train_model.py
  
  # Train with custom parameters
  python train_model.py --base-model VGG16 --epochs 50 --batch-size 32
  
  # Create dummy dataset and train
  python train_model.py --create-dummy-data --dummy-samples 200
        """
    )
    
    # Data arguments
    parser.add_argument('--data-dir', type=str, default='data',
                       help='Path to data directory (default: data)')
    parser.add_argument('--create-dummy-data', action='store_true',
                       help='Create dummy dataset for testing')
    parser.add_argument('--dummy-samples', type=int, default=100,
                       help='Number of samples per class for dummy data (default: 100)')
    
    # Model arguments
    parser.add_argument('--model-type', type=str, default='transfer',
                       choices=['transfer', 'custom'],
                       help='Type of model to use (default: transfer)')
    parser.add_argument('--base-model', type=str, default='VGG16',
                       choices=['VGG16', 'InceptionV3'],
                       help='Base model for transfer learning (default: VGG16)')
    
    # Training arguments
    parser.add_argument('--epochs', type=int, default=50,
                       help='Number of training epochs (default: 50)')
    parser.add_argument('--batch-size', type=int, default=32,
                       help='Batch size (default: 32)')
    parser.add_argument('--learning-rate', type=float, default=0.001,
                       help='Learning rate (default: 0.001)')
    
    # Output arguments
    parser.add_argument('--output-dir', type=str, default='outputs',
                       help='Output directory (default: outputs)')
    parser.add_argument('--models-dir', type=str, default='models',
                       help='Models directory (default: models)')
    
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_arguments()
    main(args)
