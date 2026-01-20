"""
Data Loading and Preprocessing Module for Brain Tumor Detection
Handles dataset loading, splitting, and augmentation
"""

import os
import numpy as np
import cv2
from PIL import Image
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class BrainTumorDataLoader:
    """
    Data loader for brain tumor MRI images with preprocessing and augmentation
    """
    
    def __init__(self, img_size=(224, 224), validation_split=0.15, test_split=0.15):
        """
        Initialize the data loader
        
        Args:
            img_size (tuple): Target image dimensions
            validation_split (float): Fraction of data for validation
            test_split (float): Fraction of data for testing
        """
        # Ensure img_size is a tuple
        if isinstance(img_size, int):
            img_size = (img_size, img_size)
        self.img_size = img_size
        self.validation_split = validation_split
        self.test_split = test_split
        
    def load_images_from_directory(self, directory_path, label):
        """
        Load all images from a directory
        
        Args:
            directory_path (str): Path to directory containing images
            label (int): Class label (0 for no tumor, 1 for tumor)
            
        Returns:
            tuple: (images array, labels array)
        """
        images = []
        labels = []
        
        if not os.path.exists(directory_path):
            logger.warning(f"Directory not found: {directory_path}")
            return np.array([]), np.array([])
        
        image_files = [f for f in os.listdir(directory_path) 
                      if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))]
        
        logger.info(f"Loading {len(image_files)} images from {directory_path}")
        
        for img_file in image_files:
            try:
                img_path = os.path.join(directory_path, img_file)
                
                # Read image
                img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
                if img is None:
                    logger.warning(f"Failed to read image: {img_path}")
                    continue
                
                # Resize image
                img = cv2.resize(img, self.img_size)
                
                # Normalize to 0-1 range
                img = img.astype(np.float32) / 255.0
                
                images.append(img)
                labels.append(label)
                
            except Exception as e:
                logger.error(f"Error processing image {img_file}: {e}")
                continue
        
        return np.array(images), np.array(labels)
    
    def prepare_dataset(self, tumor_dir, no_tumor_dir):
        """
        Prepare dataset with train/validation/test split
        
        Args:
            tumor_dir (str): Directory containing tumor images
            no_tumor_dir (str): Directory containing no-tumor images
            
        Returns:
            dict: Dictionary containing train, validation, and test datasets
        """
        logger.info("Loading tumor images...")
        tumor_images, tumor_labels = self.load_images_from_directory(tumor_dir, label=1)
        
        logger.info("Loading no-tumor images...")
        no_tumor_images, no_tumor_labels = self.load_images_from_directory(no_tumor_dir, label=0)
        
        # Combine datasets
        all_images = np.concatenate([tumor_images, no_tumor_images])
        all_labels = np.concatenate([tumor_labels, no_tumor_labels])
        
        logger.info(f"Total images loaded: {len(all_images)}")
        logger.info(f"Tumor images: {np.sum(all_labels)}, No-tumor images: {len(all_labels) - np.sum(all_labels)}")
        
        # First split: train+val vs test
        X_temp, X_test, y_temp, y_test = train_test_split(
            all_images, all_labels,
            test_size=self.test_split,
            random_state=42,
            stratify=all_labels
        )
        
        # Second split: train vs validation
        val_size = self.validation_split / (1 - self.test_split)
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp,
            test_size=val_size,
            random_state=42,
            stratify=y_temp
        )
        
        logger.info(f"Training set size: {len(X_train)}")
        logger.info(f"Validation set size: {len(X_val)}")
        logger.info(f"Test set size: {len(X_test)}")
        
        return {
            'X_train': X_train, 'y_train': y_train,
            'X_val': X_val, 'y_val': y_val,
            'X_test': X_test, 'y_test': y_test
        }
    
    def get_train_generator(self):
        """
        Get training data generator with augmentation
        
        Returns:
            ImageDataGenerator: Configured data generator for training
        """
        train_generator = ImageDataGenerator(
            rotation_range=20,
            width_shift_range=0.2,
            height_shift_range=0.2,
            horizontal_flip=True,
            zoom_range=0.2,
            fill_mode='nearest',
            rescale=1./255
        )
        return train_generator
    
    def get_val_test_generator(self):
        """
        Get validation/test data generator (no augmentation, only rescaling)
        
        Returns:
            ImageDataGenerator: Configured data generator for validation/testing
        """
        val_test_generator = ImageDataGenerator(rescale=1./255)
        return val_test_generator
    
    @staticmethod
    def convert_to_3channel(images):
        """
        Convert grayscale images to 3-channel (RGB) for model compatibility
        
        Args:
            images (np.ndarray): Grayscale images of shape (N, H, W)
            
        Returns:
            np.ndarray: 3-channel images of shape (N, H, W, 3)
        """
        return np.stack([images, images, images], axis=-1)
    
    @staticmethod
    def load_single_image(image_path, img_size=(224, 224), normalize=True):
        """
        Load and preprocess a single image for prediction
        
        Args:
            image_path (str): Path to image file
            img_size (tuple): Target image size
            normalize (bool): Whether to normalize pixel values
            
        Returns:
            np.ndarray: Preprocessed image
        """
        try:
            # Read image
            img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                raise ValueError(f"Could not read image: {image_path}")
            
            # Resize
            img = cv2.resize(img, img_size)
            
            # Normalize
            if normalize:
                img = img.astype(np.float32) / 255.0
            
            # Convert to 3-channel
            img = np.stack([img, img, img], axis=-1)
            
            # Add batch dimension
            img = np.expand_dims(img, axis=0)
            
            return img
        except Exception as e:
            logger.error(f"Error loading image: {e}")
            return None


def create_dummy_dataset(output_dir, num_samples_per_class=100, img_size=(224, 224)):
    """
    Create dummy dataset for testing purposes
    Generates random MRI-like images
    
    Args:
        output_dir (str): Output directory for the dataset
        num_samples_per_class (int): Number of samples per class
        img_size (tuple): Image dimensions
    """
    os.makedirs(os.path.join(output_dir, 'tumor'), exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'no_tumor'), exist_ok=True)
    
    logger.info("Creating dummy dataset...")
    
    # Create tumor images (with a circular region to simulate tumor)
    for i in range(num_samples_per_class):
        img = np.random.randint(50, 150, size=img_size, dtype=np.uint8)
        # Add a bright circular region (tumor)
        center = (img_size[0]//2 + np.random.randint(-30, 30), 
                 img_size[1]//2 + np.random.randint(-30, 30))
        radius = np.random.randint(20, 50)
        cv2.circle(img, center, radius, 200, -1)
        cv2.circle(img, center, radius, 150, 2)
        
        img_path = os.path.join(output_dir, 'tumor', f'tumor_{i}.png')
        cv2.imwrite(img_path, img)
    
    # Create no-tumor images
    for i in range(num_samples_per_class):
        img = np.random.randint(50, 150, size=img_size, dtype=np.uint8)
        img_path = os.path.join(output_dir, 'no_tumor', f'no_tumor_{i}.png')
        cv2.imwrite(img_path, img)
    
    logger.info(f"Dummy dataset created with {num_samples_per_class} samples per class")
