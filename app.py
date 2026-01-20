"""
Streamlit Web Application for Brain Tumor Detection
Interactive UI for image upload, prediction, and Grad-CAM visualization
"""

import streamlit as st
import os
import numpy as np
import cv2
from PIL import Image
import tensorflow as tf
import matplotlib.pyplot as plt
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Add src to path
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from data_loader import BrainTumorDataLoader
from grad_cam import GradCAM, GradCAMVisualizer


# Page config
st.set_page_config(
    page_title="Brain Tumor Detection",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main {
        padding: 0rem 0rem;
    }
    .metric-container {
        background-color: #f0f2f6;
        padding: 20px;
        border-radius: 10px;
        margin: 10px 0;
    }
    </style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model(model_path):
    """Load trained model"""
    try:
        model = tf.keras.models.load_model(model_path)
        return model
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None


def preprocess_image(image, img_size=(224, 224)):
    """Preprocess image for model prediction"""
    if isinstance(image, str):  # File path
        img = cv2.imread(image, cv2.IMREAD_GRAYSCALE)
    else:  # PIL Image
        img = np.array(image)
        if len(img.shape) == 3:
            img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    
    # Resize
    img = cv2.resize(img, img_size)
    
    # Normalize
    img = img.astype(np.float32) / 255.0
    
    # Convert to 3-channel
    img = np.stack([img, img, img], axis=-1)
    
    # Add batch dimension
    img = np.expand_dims(img, axis=0)
    
    return img


def main():
    """Main Streamlit app"""
    
    # Sidebar
    st.sidebar.title("🧠 Brain Tumor Detection")
    st.sidebar.markdown("---")
    
    page = st.sidebar.radio(
        "Select Page",
        ["Home", "Upload & Predict", "About", "Model Info"]
    )
    
    st.sidebar.markdown("---")
    st.sidebar.info(
        "This application uses a deep learning model to detect brain tumors "
        "in MRI images. Upload an MRI scan to get a prediction with confidence score."
    )
    
    if page == "Home":
        show_home()
    
    elif page == "Upload & Predict":
        show_upload_predict()
    
    elif page == "About":
        show_about()
    
    elif page == "Model Info":
        show_model_info()


def show_home():
    """Home page"""
    st.title("🧠 Brain Tumor Detection System")
    
    st.markdown("""
    ## Welcome to Brain Tumor Detection AI
    
    This application uses advanced deep learning techniques to detect brain tumors 
    in MRI (Magnetic Resonance Imaging) scans.
    
    ### Key Features:
    
    - **🎯 Accurate Detection**: State-of-the-art deep learning model trained on MRI images
    - **📊 Confidence Scores**: Get prediction probabilities with each diagnosis
    - **🔍 Explainability**: Grad-CAM visualization shows which regions the model focuses on
    - **⚡ Fast Processing**: Get results in seconds
    
    ### How to Use:
    
    1. Navigate to **Upload & Predict** page
    2. Upload an MRI brain scan image (PNG, JPG, JPEG, BMP)
    3. Click "Predict" to get the diagnosis
    4. View the Grad-CAM heatmap for model explainability
    
    ### Supported Image Formats:
    - PNG (.png)
    - JPEG (.jpg, .jpeg)
    - Bitmap (.bmp)
    
    ### Recommended Image Size:
    - Width: 224px
    - Height: 224px
    
    ---
    
    **Disclaimer**: This tool is for educational and research purposes only. 
    It should not be used as a substitute for professional medical diagnosis.
    Always consult with qualified medical professionals for accurate diagnosis.
    """)


def show_upload_predict():
    """Upload and predict page"""
    st.title("🩻 Upload MRI Scan & Get Prediction")
    
    # Check if model exists
    model_path = os.path.join(os.path.dirname(__file__), 'outputs', 'VGG16_best_model.h5')
    
    if not os.path.exists(model_path):
        st.warning("⚠️ Model file not found. Please ensure the model is trained and saved.")
        st.info("Expected path: `outputs/VGG16_best_model.h5`")
        return
    
    # Load model
    model = load_model(model_path)
    if model is None:
        return
    
    # Create columns
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("📤 Upload Image")
        
        upload_method = st.radio("Choose upload method:", 
                                 ["Upload from Computer", "Use Sample Image"])
        
        if upload_method == "Upload from Computer":
            uploaded_file = st.file_uploader(
                "Choose an MRI brain scan image",
                type=['png', 'jpg', 'jpeg', 'bmp']
            )
            
            if uploaded_file:
                image = Image.open(uploaded_file)
                st.image(image, caption="Uploaded Image", use_column_width=True)
        
        else:  # Sample image
            # Create a sample image for demo
            sample_img_array = np.random.randint(50, 150, size=(224, 224), dtype=np.uint8)
            center = (112, 112)
            radius = 40
            cv2.circle(sample_img_array, center, radius, 200, -1)
            cv2.circle(sample_img_array, center, radius, 150, 2)
            
            image = Image.fromarray(sample_img_array, mode='L')
            st.image(image, caption="Sample MRI Image", use_column_width=True)
    
    with col2:
        st.subheader("🔮 Prediction Results")
        
        if st.button("🚀 Make Prediction", key="predict_btn"):
            with st.spinner("Processing image..."):
                try:
                    # Preprocess
                    img_array = preprocess_image(image)
                    
                    # Predict
                    prediction = model.predict(img_array, verbose=0)[0][0]
                    
                    # Display results
                    st.success("Prediction Complete!")
                    
                    # Prediction
                    if prediction > 0.5:
                        label = "🔴 TUMOR DETECTED"
                        confidence = prediction
                        color = "red"
                    else:
                        label = "🟢 NO TUMOR"
                        confidence = 1 - prediction
                        color = "green"
                    
                    st.markdown(f"### <span style='color:{color}'>{label}</span>", 
                               unsafe_allow_html=True)
                    
                    # Confidence
                    col_conf1, col_conf2 = st.columns(2)
                    with col_conf1:
                        st.metric("Confidence", f"{confidence*100:.2f}%")
                    with col_conf2:
                        st.metric("Uncertainty", f"{(1-confidence)*100:.2f}%")
                    
                    # Progress bar
                    st.write("**Prediction Distribution:**")
                    no_tumor_prob = 1 - prediction
                    col_tumor, col_no_tumor = st.columns(2)
                    with col_tumor:
                        st.write("Tumor Probability")
                        st.progress(prediction)
                        st.caption(f"{prediction*100:.1f}%")
                    with col_no_tumor:
                        st.write("No Tumor Probability")
                        st.progress(no_tumor_prob)
                        st.caption(f"{no_tumor_prob*100:.1f}%")
                
                except Exception as e:
                    st.error(f"Error making prediction: {e}")
    
    # Grad-CAM section
    st.markdown("---")
    st.subheader("🔍 Explainability - Grad-CAM Visualization")
    
    st.info(
        "Grad-CAM (Gradient-weighted Class Activation Map) highlights the regions "
        "of the image that the model considered important for its prediction."
    )
    
    if st.button("🔬 Generate Grad-CAM", key="gradcam_btn"):
        with st.spinner("Generating Grad-CAM..."):
            try:
                # Generate Grad-CAM
                grad_cam = GradCAM(model)
                cam = grad_cam.generate_cam(img_array)
                
                if cam is None:
                    st.error("Failed to generate Grad-CAM")
                else:
                    # Get original image
                    original_img = np.array(image)
                    if len(original_img.shape) == 3:
                        original_img = cv2.cvtColor(original_img, cv2.COLOR_RGB2GRAY)
                    
                    original_img = cv2.resize(original_img, (224, 224))
                    original_img = original_img.astype(np.float32) / 255.0
                    
                    # Overlay
                    overlaid = grad_cam.overlay_cam_on_image(original_img, cam, alpha=0.5)
                    
                    # Display
                    col_viz1, col_viz2, col_viz3 = st.columns(3)
                    
                    with col_viz1:
                        st.image(original_img, caption="Original MRI", use_column_width=True, 
                                channels='GRAY')
                    
                    with col_viz2:
                        st.image(cam, caption="Grad-CAM Heatmap", use_column_width=True, 
                                cmap='jet')
                    
                    with col_viz3:
                        st.image(overlaid, caption="Overlay", use_column_width=True)
                    
                    st.success("Grad-CAM generated successfully!")
                    st.markdown("""
                    **Interpretation:**
                    - 🔴 Red regions: Model considers these areas highly relevant for tumor detection
                    - 🟡 Yellow regions: Moderately relevant areas
                    - 🟢 Green/Blue regions: Less relevant areas
                    """)
            
            except Exception as e:
                st.error(f"Error generating Grad-CAM: {e}")


def show_about():
    """About page"""
    st.title("ℹ️ About This Project")
    
    st.markdown("""
    ## Brain Tumor Detection using Deep Learning
    
    ### Project Overview
    
    This project implements an end-to-end brain tumor detection system using 
    convolutional neural networks (CNNs) and transfer learning.
    
    ### Problem Statement
    
    Brain tumors are serious medical conditions that require early detection for 
    better treatment outcomes. Manual detection from MRI scans is time-consuming 
    and subject to human error. This project automates the detection process 
    using deep learning.
    
    ### Dataset
    
    - **Source**: MRI brain scans
    - **Classes**: Binary classification (Tumor / No Tumor)
    - **Preprocessing**: 
      - Image resizing to 224×224 pixels
      - Pixel normalization
      - Data augmentation (rotation, zoom, flipping)
    
    ### Model Architecture
    
    - **Base Model**: VGG16 pre-trained on ImageNet
    - **Transfer Learning**: Frozen base layers + fine-tuning
    - **Custom Head**: 
      - Global Average Pooling
      - Dense layers with batch normalization
      - Dropout for regularization
      - Sigmoid activation for binary classification
    
    ### Training Details
    
    - **Optimizer**: Adam (learning rate: 0.001)
    - **Loss Function**: Binary Cross-Entropy
    - **Metrics**: Accuracy, Precision, Recall, F1-Score
    - **Regularization**: 
      - Dropout (rate: 0.5)
      - Batch Normalization
      - Early Stopping
    
    ### Performance Metrics
    
    The model is evaluated using:
    - **Confusion Matrix**: True/False Positives and Negatives
    - **Classification Report**: Precision, Recall, F1-Score
    - **ROC-AUC Curve**: Model discrimination ability
    - **Precision-Recall Curve**: Trade-off between precision and recall
    
    ### Explainability
    
    **Grad-CAM (Gradient-weighted Class Activation Map)**:
    - Visualizes which image regions influence predictions
    - Provides model transparency
    - Helps validate model reasoning
    - Builds clinical confidence
    
    ### Technologies Used
    
    - **Deep Learning**: TensorFlow, Keras
    - **Data Processing**: NumPy, OpenCV, Pandas
    - **Visualization**: Matplotlib, Seaborn
    - **Deployment**: Streamlit
    - **Machine Learning**: Scikit-learn
    
    ### File Structure
    
    ```
    brain_tumor_detection/
    ├── data/                    # Dataset directory
    ├── models/                  # Saved models
    ├── notebooks/               # Jupyter notebooks
    ├── outputs/                 # Outputs and visualizations
    ├── src/
    │   ├── data_loader.py       # Data loading and preprocessing
    │   ├── model_builder.py     # Model architecture
    │   ├── train.py             # Training pipeline
    │   ├── evaluate.py          # Evaluation and visualization
    │   └── grad_cam.py          # Grad-CAM implementation
    ├── app.py                   # Streamlit application
    ├── train_model.py           # Training script
    ├── requirements.txt         # Dependencies
    └── README.md                # Documentation
    ```
    
    ### Future Improvements
    
    - Multi-class classification (different tumor types)
    - 3D CNN for volumetric analysis
    - Integration with DICOM format
    - Model ensemble methods
    - Real-time batch processing
    
    ### Disclaimer
    
    This project is for educational purposes only. It should not be used for 
    actual medical diagnosis without professional validation and approval.
    """)


def show_model_info():
    """Model information page"""
    st.title("📋 Model Information")
    
    model_path = os.path.join(os.path.dirname(__file__), 'outputs', 'VGG16_best_model.h5')
    
    if not os.path.exists(model_path):
        st.warning("Model file not found.")
        return
    
    model = load_model(model_path)
    if model is None:
        return
    
    st.subheader("Model Architecture")
    
    # Model summary
    model_summary = []
    model.summary(print_fn=lambda x: model_summary.append(x))
    summary_text = '\n'.join(model_summary)
    
    st.text(summary_text)
    
    st.subheader("Model Statistics")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        total_params = model.count_params()
        st.metric("Total Parameters", f"{total_params:,}")
    
    with col2:
        trainable_params = sum([tf.size(w).numpy() for w in model.trainable_weights])
        st.metric("Trainable Parameters", f"{trainable_params:,}")
    
    with col3:
        non_trainable_params = sum([tf.size(w).numpy() for w in model.non_trainable_weights])
        st.metric("Non-trainable Parameters", f"{non_trainable_params:,}")
    
    st.subheader("Input/Output Configuration")
    
    col_in, col_out = st.columns(2)
    
    with col_in:
        st.write("**Input Shape:**")
        st.code(str(model.input_shape))
    
    with col_out:
        st.write("**Output Shape:**")
        st.code(str(model.output_shape))
    
    st.subheader("Layers")
    
    layers_info = []
    for layer in model.layers:
        layers_info.append({
            'Layer': layer.name,
            'Type': layer.__class__.__name__,
            'Output Shape': str(layer.output_shape),
            'Params': layer.count_params()
        })
    
    st.dataframe(layers_info, use_container_width=True)


if __name__ == "__main__":
    main()
