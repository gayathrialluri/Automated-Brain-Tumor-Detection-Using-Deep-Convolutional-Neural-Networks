"""
Example Usage of Brain Tumor Detection System
Demonstrates how to use the project programmatically
"""

# ============================================================================
# Example 1: Basic Training Pipeline
# ============================================================================

def example_basic_training():
    """
    Basic training with default settings
    """
    import sys
    sys.path.insert(0, 'src')
    
    from data_loader import BrainTumorDataLoader, create_dummy_dataset
    from model_builder import create_model
    from train import TrainingPipeline
    from evaluate import ModelEvaluator
    
    # Create dummy dataset
    print("Creating dummy dataset...")
    create_dummy_dataset('data', num_samples_per_class=100)
    
    # Load data
    print("Loading data...")
    loader = BrainTumorDataLoader()
    dataset = loader.prepare_dataset('data/tumor', 'data/no_tumor')
    
    X_train = loader.convert_to_3channel(dataset['X_train'])
    X_val = loader.convert_to_3channel(dataset['X_val'])
    X_test = loader.convert_to_3channel(dataset['X_test'])
    
    # Create model
    print("Building model...")
    model = create_model(model_type='transfer', base_model='VGG16')
    
    # Train
    print("Training...")
    pipeline = TrainingPipeline(model, model_name='VGG16', output_dir='outputs')
    history = pipeline.train(
        X_train, dataset['y_train'],
        X_val, dataset['y_val'],
        epochs=10,
        batch_size=32
    )
    
    # Evaluate
    print("Evaluating...")
    evaluator = ModelEvaluator(model, output_dir='outputs')
    results = evaluator.evaluate(X_test, dataset['y_test'])
    
    print(f"\nResults:")
    print(f"Accuracy:  {results['accuracy']:.4f}")
    print(f"Precision: {results['precision']:.4f}")
    print(f"Recall:    {results['recall']:.4f}")
    print(f"F1-Score:  {results['f1_score']:.4f}")
    print(f"ROC-AUC:   {results['roc_auc']:.4f}")


# ============================================================================
# Example 2: Custom Training with Hyperparameters
# ============================================================================

def example_custom_training():
    """
    Training with custom hyperparameters
    """
    import sys
    sys.path.insert(0, 'src')
    
    from data_loader import BrainTumorDataLoader
    from model_builder import TransferLearningModel
    from train import TrainingPipeline
    
    # Load data
    loader = BrainTumorDataLoader(img_size=(224, 224))
    dataset = loader.prepare_dataset('data/tumor', 'data/no_tumor')
    
    X_train = loader.convert_to_3channel(dataset['X_train'])
    X_val = loader.convert_to_3channel(dataset['X_val'])
    
    # Build custom model
    model_builder = TransferLearningModel(
        model_name='VGG16',
        num_classes=2,
        input_shape=(224, 224, 3)
    )
    
    model_builder.build_model(
        freeze_base=True,
        num_dense_units=512,
        dropout_rate=0.5
    )
    
    model_builder.compile_model(learning_rate=0.0001)  # Lower LR
    
    # Train with custom settings
    pipeline = TrainingPipeline(
        model_builder.get_model(),
        model_name='CustomVGG16'
    )
    
    history = pipeline.train(
        X_train, dataset['y_train'],
        X_val, dataset['y_val'],
        epochs=20,
        batch_size=16  # Smaller batch
    )


# ============================================================================
# Example 3: Make Predictions
# ============================================================================

def example_make_prediction():
    """
    Make prediction on a single image
    """
    import sys
    sys.path.insert(0, 'src')
    
    import tensorflow as tf
    from data_loader import BrainTumorDataLoader
    
    # Load model
    model = tf.keras.models.load_model('models/best_model.h5')
    
    # Load and preprocess image
    img = BrainTumorDataLoader.load_single_image('data/tumor/tumor_001.png')
    
    # Make prediction
    prediction = model.predict(img)
    confidence = prediction[0][0]
    
    label = "Tumor" if confidence > 0.5 else "No Tumor"
    
    print(f"Prediction: {label}")
    print(f"Confidence: {confidence*100:.2f}%")


# ============================================================================
# Example 4: Generate Grad-CAM
# ============================================================================

def example_gradcam_visualization():
    """
    Generate Grad-CAM for explainability
    """
    import sys
    sys.path.insert(0, 'src')
    
    import tensorflow as tf
    from grad_cam import GradCAMVisualizer
    from data_loader import BrainTumorDataLoader
    
    # Load model
    model = tf.keras.models.load_model('models/best_model.h5')
    
    # Load test data
    loader = BrainTumorDataLoader()
    dataset = loader.prepare_dataset('data/tumor', 'data/no_tumor')
    
    X_test = loader.convert_to_3channel(dataset['X_test'])
    
    # Get predictions
    predictions = model.predict(X_test)
    
    # Visualize Grad-CAM
    visualizer = GradCAMVisualizer(output_dir='outputs')
    visualizer.visualize_gradcam(
        model=model,
        images=X_test[:9],
        labels=dataset['y_test'][:9],
        predictions=predictions[:9],
        num_samples=9
    )
    
    print("Grad-CAM visualization saved!")


# ============================================================================
# Example 5: Evaluation and Visualization
# ============================================================================

def example_evaluation_visualization():
    """
    Complete evaluation and visualization
    """
    import sys
    sys.path.insert(0, 'src')
    
    import tensorflow as tf
    from data_loader import BrainTumorDataLoader
    from evaluate import ModelEvaluator, TrainingVisualizer
    
    # Load model
    model = tf.keras.models.load_model('models/best_model.h5')
    
    # Load test data
    loader = BrainTumorDataLoader()
    dataset = loader.prepare_dataset('data/tumor', 'data/no_tumor')
    X_test = loader.convert_to_3channel(dataset['X_test'])
    
    # Evaluate
    evaluator = ModelEvaluator(model, output_dir='outputs')
    results = evaluator.evaluate(X_test, dataset['y_test'])
    
    # Get classification report
    report = evaluator.get_classification_report()
    
    # Visualize
    evaluator.plot_confusion_matrix(save=True)
    evaluator.plot_roc_curve(save=True)
    evaluator.plot_precision_recall_curve(save=True)
    
    # Plot sample predictions
    visualizer = TrainingVisualizer(output_dir='outputs')
    visualizer.plot_sample_predictions(
        X_test[:9],
        dataset['y_test'][:9],
        model,
        num_samples=9,
        save=True
    )
    
    print("Evaluation complete! Check outputs/ directory.")


# ============================================================================
# Example 6: Fine-tuning Pre-trained Model
# ============================================================================

def example_finetuning():
    """
    Fine-tune pre-trained model with frozen base
    """
    import sys
    sys.path.insert(0, 'src')
    
    import tensorflow as tf
    from data_loader import BrainTumorDataLoader
    from train import fine_tune_model
    
    # Load base model
    model = tf.keras.models.load_model('models/best_model.h5')
    
    # Load data
    loader = BrainTumorDataLoader()
    dataset = loader.prepare_dataset('data/tumor', 'data/no_tumor')
    
    X_train = loader.convert_to_3channel(dataset['X_train'])
    X_val = loader.convert_to_3channel(dataset['X_val'])
    
    # Fine-tune
    history = fine_tune_model(
        model,
        X_train, dataset['y_train'],
        X_val, dataset['y_val'],
        epochs=10,
        learning_rate=1e-4
    )
    
    print("Fine-tuning complete!")


# ============================================================================
# Example 7: Data Augmentation Example
# ============================================================================

def example_data_augmentation():
    """
    Demonstrate data augmentation
    """
    import sys
    sys.path.insert(0, 'src')
    
    import matplotlib.pyplot as plt
    from data_loader import BrainTumorDataLoader
    
    # Load data
    loader = BrainTumorDataLoader()
    dataset = loader.prepare_dataset('data/tumor', 'data/no_tumor')
    
    # Get augmentation generators
    train_gen = loader.get_train_generator()
    
    # Apply augmentation to sample
    X_sample = dataset['X_train'][:1]
    
    # Generate augmented versions
    fig, axes = plt.subplots(3, 3, figsize=(9, 9))
    for i, ax in enumerate(axes.flat):
        # Apply random augmentation
        augmented = train_gen.random_transform(X_sample[0])
        ax.imshow(augmented, cmap='gray')
        ax.set_title(f"Augmented {i+1}")
        ax.axis('off')
    
    plt.tight_layout()
    plt.savefig('outputs/augmented_samples.png')
    print("Augmented samples saved!")


# ============================================================================
# Example 8: Complete Pipeline
# ============================================================================

def example_complete_pipeline():
    """
    Complete end-to-end pipeline
    """
    import sys
    sys.path.insert(0, 'src')
    
    print("=" * 80)
    print("COMPLETE BRAIN TUMOR DETECTION PIPELINE")
    print("=" * 80)
    
    # Step 1: Data
    print("\n[1/5] DATA LOADING")
    from data_loader import BrainTumorDataLoader, create_dummy_dataset
    create_dummy_dataset('data', num_samples_per_class=50)
    
    loader = BrainTumorDataLoader()
    dataset = loader.prepare_dataset('data/tumor', 'data/no_tumor')
    
    X_train = loader.convert_to_3channel(dataset['X_train'])
    X_val = loader.convert_to_3channel(dataset['X_val'])
    X_test = loader.convert_to_3channel(dataset['X_test'])
    
    print(f"   Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")
    
    # Step 2: Model
    print("\n[2/5] MODEL BUILDING")
    from model_builder import create_model
    model = create_model('transfer', 'VGG16')
    print(f"   Model created with {model.count_params():,} parameters")
    
    # Step 3: Training
    print("\n[3/5] TRAINING")
    from train import TrainingPipeline
    pipeline = TrainingPipeline(model, 'VGG16', 'outputs')
    history = pipeline.train(
        X_train, dataset['y_train'],
        X_val, dataset['y_val'],
        epochs=5,
        batch_size=32
    )
    print("   Training complete!")
    
    # Step 4: Evaluation
    print("\n[4/5] EVALUATION")
    from evaluate import ModelEvaluator, TrainingVisualizer
    evaluator = ModelEvaluator(model, 'outputs')
    results = evaluator.evaluate(X_test, dataset['y_test'])
    print(f"   Accuracy: {results['accuracy']:.4f}")
    print(f"   ROC-AUC: {results['roc_auc']:.4f}")
    
    # Step 5: Visualization
    print("\n[5/5] VISUALIZATION")
    visualizer = TrainingVisualizer('outputs')
    visualizer.plot_training_curves(history, save=True)
    evaluator.plot_confusion_matrix(save=True)
    evaluator.plot_roc_curve(save=True)
    visualizer.plot_sample_predictions(X_test[:9], dataset['y_test'][:9], 
                                       model, num_samples=9, save=True)
    print("   Visualizations saved!")
    
    print("\n" + "=" * 80)
    print("PIPELINE COMPLETE!")
    print("=" * 80)


# ============================================================================
# MAIN: Run Examples
# ============================================================================

if __name__ == '__main__':
    import sys
    
    examples = {
        '1': ('Basic Training', example_basic_training),
        '2': ('Custom Training', example_custom_training),
        '3': ('Make Prediction', example_make_prediction),
        '4': ('Grad-CAM Visualization', example_gradcam_visualization),
        '5': ('Evaluation & Visualization', example_evaluation_visualization),
        '6': ('Fine-tuning', example_finetuning),
        '7': ('Data Augmentation', example_data_augmentation),
        '8': ('Complete Pipeline', example_complete_pipeline),
    }
    
    print("\n" + "=" * 80)
    print("BRAIN TUMOR DETECTION - EXAMPLE USAGE")
    print("=" * 80)
    print("\nAvailable Examples:\n")
    
    for key, (name, _) in examples.items():
        print(f"  {key}. {name}")
    
    print("\nUsage: python examples.py <example_number>")
    print("       python examples.py 1    # Run Basic Training")
    print("       python examples.py 8    # Run Complete Pipeline")
    print("\n" + "=" * 80)
    
    if len(sys.argv) > 1:
        choice = sys.argv[1]
        if choice in examples:
            name, func = examples[choice]
            print(f"\nRunning: {name}\n")
            func()
        else:
            print(f"Invalid choice: {choice}")
    else:
        print("\nRun with example number to execute.")
        print("Example: python examples.py 8")
