"""
Grad-CAM Implementation for Model Explainability
Visualizes which regions of the image the model focuses on
"""

import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import cv2
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class GradCAM:
    """
    Gradient-weighted Class Activation Mapping for model explainability
    """
    
    def __init__(self, model, layer_name=None):
        """
        Initialize Grad-CAM
        
        Args:
            model: Keras model
            layer_name: Name of the layer to compute gradients from
                       If None, uses the last convolutional layer
        """
        self.model = model
        
        # If layer_name not specified, find the last convolutional layer
        if layer_name is None:
            for layer in reversed(model.layers):
                if 'conv' in layer.name.lower():
                    layer_name = layer.name
                    break
        
        self.layer_name = layer_name
        logger.info(f"Using layer: {layer_name}")
        
        # Create a model that maps the input to the output of the target layer
        self.grad_model = tf.keras.models.Model(
            [model.inputs],
            [model.get_layer(layer_name).output, model.output]
        )
    
    def generate_cam(self, img, pred_index=None, use_guided=False):
        """
        Generate Class Activation Map
        
        Args:
            img (np.ndarray): Input image (1, H, W, 3)
            pred_index (int): Index of the class to compute gradients for
            use_guided (bool): Whether to use guided backpropagation
            
        Returns:
            np.ndarray: Grad-CAM heatmap
        """
        if len(img.shape) != 4:
            raise ValueError(f"Expected 4D input, got shape {img.shape}")
        
        img = tf.convert_to_tensor(img, dtype=tf.float32)
        
        with tf.GradientTape() as tape:
            tape.watch(img)
            conv_outputs, predictions = self.grad_model(img)
            
            if pred_index is None:
                pred_index = tf.argmax(predictions[0])
            
            class_channel = predictions[:, pred_index]
        
        # Compute gradients
        grads = tape.gradient(class_channel, conv_outputs)
        
        if grads is None:
            logger.warning("Gradients are None. Check model architecture.")
            return None
        
        # Global average pooling of gradients
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
        
        # Weight the activation maps
        conv_outputs = conv_outputs[0]
        cam = conv_outputs @ pooled_grads[..., tf.newaxis]
        cam = tf.squeeze(cam, axis=-1)
        
        # Normalize
        cam = tf.maximum(cam, 0)  # ReLU
        cam = cam / (tf.reduce_max(cam) + 1e-8)
        
        return cam.numpy()
    
    def overlay_cam_on_image(self, img, cam, alpha=0.5):
        """
        Overlay Grad-CAM heatmap on original image
        
        Args:
            img (np.ndarray): Original image
            cam (np.ndarray): Grad-CAM heatmap
            alpha (float): Transparency of heatmap
            
        Returns:
            np.ndarray: Overlaid image
        """
        # Resize CAM to match image size
        cam_resized = cv2.resize(cam, (img.shape[1], img.shape[0]))
        
        # Normalize to 0-255
        cam_resized = (cam_resized * 255).astype(np.uint8)
        
        # Apply colormap
        heatmap = cv2.applyColorMap(cam_resized, cv2.COLORMAP_JET)
        
        # Convert image to uint8 if necessary
        if img.max() <= 1:
            img_uint8 = (img * 255).astype(np.uint8)
        else:
            img_uint8 = img.astype(np.uint8)
        
        # Ensure image is 3-channel
        if len(img_uint8.shape) == 2:
            img_uint8 = cv2.cvtColor(img_uint8, cv2.COLOR_GRAY2BGR)
        
        # Overlay
        overlaid = cv2.addWeighted(img_uint8, 1 - alpha, heatmap, alpha, 0)
        
        return overlaid


class GradCAMVisualizer:
    """
    Visualizer for Grad-CAM results
    """
    
    def __init__(self, output_dir='outputs'):
        """
        Initialize visualizer
        
        Args:
            output_dir: Directory to save outputs
        """
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
    
    def visualize_gradcam(self, model, images, labels, predictions, 
                         save=True, num_samples=9):
        """
        Visualize Grad-CAM for multiple images
        
        Args:
            model: Trained Keras model
            images: Input images
            labels: True labels
            predictions: Model predictions
            save: Whether to save figure
            num_samples: Number of samples to visualize
        """
        grad_cam = GradCAM(model)
        
        n_cols = 3
        n_rows = num_samples // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 5 * n_rows))
        axes = axes.flatten() if num_samples > 1 else [axes]
        
        for idx in range(min(num_samples, len(images))):
            ax = axes[idx]
            
            img = images[idx]
            label = labels[idx]
            pred_prob = predictions[idx][0]
            
            # Generate Grad-CAM
            cam = grad_cam.generate_cam(np.expand_dims(img, axis=0))
            
            if cam is None:
                logger.warning(f"Failed to generate CAM for sample {idx}")
                continue
            
            # Get original image for overlay
            if img.shape[-1] == 3:
                img_display = img[:, :, 0]  # Use first channel
            else:
                img_display = img
            
            # Overlay CAM on image
            overlaid = grad_cam.overlay_cam_on_image(img_display, cam)
            
            # Display
            ax.imshow(overlaid)
            
            true_label = 'Tumor' if label == 1 else 'No Tumor'
            pred_label = 'Tumor' if pred_prob > 0.5 else 'No Tumor'
            
            ax.set_title(f'True: {true_label}\nPred: {pred_label} ({pred_prob:.2%})\nGrad-CAM')
            ax.axis('off')
        
        plt.tight_layout()
        
        if save:
            path = os.path.join(self.output_dir, 'gradcam_visualization.png')
            plt.savefig(path, dpi=300, bbox_inches='tight')
            logger.info(f"Grad-CAM visualization saved to {path}")
        
        plt.close()
    
    @staticmethod
    def visualize_single_image_gradcam(model, image_path, img_size=(224, 224), 
                                       output_path=None, alpha=0.5):
        """
        Generate and visualize Grad-CAM for a single image
        
        Args:
            model: Trained Keras model
            image_path: Path to input image
            img_size: Size to resize image to
            output_path: Path to save output (if None, doesn't save)
            alpha: Alpha for overlay
            
        Returns:
            np.ndarray: Overlaid image with Grad-CAM
        """
        try:
            # Load and preprocess image
            from data_loader import BrainTumorDataLoader
            img_array = BrainTumorDataLoader.load_single_image(image_path, img_size)
            
            if img_array is None:
                logger.error(f"Failed to load image: {image_path}")
                return None
            
            # Generate Grad-CAM
            grad_cam = GradCAM(model)
            cam = grad_cam.generate_cam(img_array)
            
            if cam is None:
                logger.error("Failed to generate Grad-CAM")
                return None
            
            # Load original image for visualization
            original_img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
            original_img = cv2.resize(original_img, img_size)
            original_img = original_img.astype(np.float32) / 255.0
            
            # Overlay
            overlaid = grad_cam.overlay_cam_on_image(original_img, cam, alpha=alpha)
            
            # Get prediction
            pred = model.predict(img_array, verbose=0)[0][0]
            
            # Visualization
            fig, axes = plt.subplots(1, 3, figsize=(15, 5))
            
            # Original
            axes[0].imshow(original_img, cmap='gray')
            axes[0].set_title('Original Image')
            axes[0].axis('off')
            
            # Heatmap
            axes[1].imshow(cam, cmap='jet')
            axes[1].set_title('Grad-CAM Heatmap')
            axes[1].axis('off')
            
            # Overlay
            axes[2].imshow(overlaid)
            pred_label = 'Tumor' if pred > 0.5 else 'No Tumor'
            axes[2].set_title(f'Overlay\nPrediction: {pred_label} ({pred:.2%})')
            axes[2].axis('off')
            
            plt.tight_layout()
            
            if output_path:
                os.makedirs(os.path.dirname(output_path), exist_ok=True)
                plt.savefig(output_path, dpi=300, bbox_inches='tight')
                logger.info(f"Grad-CAM saved to {output_path}")
            
            plt.close()
            
            return overlaid
        
        except Exception as e:
            logger.error(f"Error in Grad-CAM visualization: {e}")
            return None
