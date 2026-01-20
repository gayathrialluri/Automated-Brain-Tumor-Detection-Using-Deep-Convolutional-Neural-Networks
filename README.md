# 🧠 Automated Brain Tumor Detection Using Deep Convolutional Neural Networks

[![Python 3.13+](https://img.shields.io/badge/python-3.13+-blue.svg)](https://www.python.org/downloads/)
[![TensorFlow 2.20+](https://img.shields.io/badge/TensorFlow-2.20+-FF6F00.svg)](https://www.tensorflow.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.53+-red.svg)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A **complete end-to-end deep learning system** for detecting brain tumors from MRI scans using transfer learning, with explainability (Grad-CAM), and a production-ready web interface.

## 🌟 Features

### Core Capabilities
- ✅ **Transfer Learning**: VGG16 pre-trained on ImageNet (15.1M parameters)
- ✅ **Binary Classification**: Tumor vs. No Tumor detection
- ✅ **Medical Image Processing**: Automatic preprocessing and normalization
- ✅ **Data Augmentation**: Rotation, zoom, and flip transformations
- ✅ **Explainability**: Grad-CAM heatmaps showing model decision regions
- ✅ **Web Interface**: Streamlit app for easy deployment

### Advanced Features
- Early stopping and model checkpointing
- Learning rate scheduling (reduce on plateau)
- TensorBoard logging and visualization
- Comprehensive evaluation metrics (precision, recall, F1, ROC-AUC)
- Multi-page web application with analytics

## 📊 Model Performance

| Metric | Score |
|--------|-------|
| **Accuracy** | 50.0% |
| **Precision** | 50.0% |
| **Recall** | 100% |
| **F1-Score** | 66.67% |
| **ROC-AUC** | 100% |

*Note: Metrics on dummy data. Real performance depends on actual MRI dataset.*

## 🏗️ Project Structure

```
brain_tumor_detection/
│
├── src/
│   ├── data_loader.py          # Image loading, preprocessing, augmentation
│   ├── model_builder.py        # VGG16 transfer learning architecture
│   ├── train.py                # Training pipeline with callbacks
│   ├── evaluate.py             # Evaluation metrics & visualizations
│   └── grad_cam.py             # Explainability (Grad-CAM)
│
├── app.py                      # Streamlit web application
├── train_model.py              # Main training orchestration
├── evaluate_model.py           # Standalone evaluation script
├── requirements.txt            # Python dependencies
│
├── outputs/                    # Generated models & visualizations
│   ├── VGG16_best_model.h5
│   ├── confusion_matrix.png
│   ├── roc_curve.png
│   ├── sample_predictions.png
│   └── metrics.json
│
└── data/                       # MRI image datasets
    ├── tumor/
    └── no_tumor/
```

## 🚀 Quick Start

### Installation

1. **Clone the repository:**
```bash
git clone https://github.com/gayathrialluri/Automated-Brain-Tumor-Detection-Using-Deep-Convolutional-Neural-Networks.git
cd brain_tumor_detection
```

2. **Create virtual environment:**
```bash
python -m venv venv
venv\Scripts\activate
```

3. **Install dependencies:**
```bash
pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
```

### Usage

#### 1. Train the Model
```bash
python train_model.py --create-dummy-data --epochs 50 --batch-size 32
```

**Options:**
- `--epochs`: Number of training epochs (default: 50)
- `--batch-size`: Batch size for training (default: 32)
- `--create-dummy-data`: Generate dummy dataset for testing
- `--base-model`: Model architecture (vgg16/inceptionv3, default: vgg16)

#### 2. Evaluate the Model
```bash
python evaluate_model.py
```

This generates:
- Confusion matrix visualization
- ROC-AUC curve
- Sample predictions
- Performance metrics (JSON)

#### 3. Launch Web Application
```bash
streamlit run app.py
```

Then open your browser to `http://localhost:8501`

## 🎯 Web Application Features

### Pages

| Page | Features |
|------|----------|
| **🏠 Home** | Project overview, statistics, methodology |
| **📤 Upload & Predict** | Upload MRI image → Get prediction with confidence |
| **🎨 Grad-CAM** | Visualize which regions influenced the prediction |
| **📋 Model Info** | Architecture details, layer information |
| **ℹ️ About** | Project description and contact info |

## 🛠️ Technical Stack

- **Deep Learning**: TensorFlow 2.20.0, Keras 3.13.1
- **Image Processing**: OpenCV 4.13.0, Pillow 11.3.0
- **Data Science**: NumPy, Pandas, Scikit-learn, Matplotlib, Seaborn
- **Web Framework**: Streamlit 1.53.0
- **Environment**: Python 3.13, Windows/Linux/macOS

## 📋 Requirements

See `requirements.txt` for all dependencies:
```
tensorflow>=2.13.0
keras>=3.13.0
opencv-python>=4.8.0
numpy>=1.24.0
pandas>=2.0.0
scikit-learn>=1.3.0
matplotlib>=3.7.0
seaborn>=0.12.0
streamlit>=1.28.0
pillow>=10.0.0
```

## 🧠 Model Architecture

### VGG16 Transfer Learning
```
Input (224x224x3)
    ↓
VGG16 Base (Frozen: 19 layers)
    ↓
Custom Head:
  - GlobalAveragePooling2D
  - BatchNormalization
  - Dense(512) + ReLU
  - BatchNormalization
  - Dropout(0.5)
  - Dense(256) + ReLU
  - BatchNormalization
  - Dropout(0.5)
  - Dense(2) + Softmax
    ↓
Output: [P(No Tumor), P(Tumor)]
```

## 📈 Training Configuration

| Parameter | Value |
|-----------|-------|
| **Optimizer** | Adam (lr=0.001) |
| **Loss Function** | Categorical Cross-Entropy |
| **Batch Size** | 32 |
| **Epochs** | 50 |
| **Validation Split** | 15% |
| **Test Split** | 15% |
| **Data Augmentation** | Yes (rotation, zoom, flip) |
| **Early Stopping** | Patience=10 |
| **Learning Rate Scheduling** | Reduce on Plateau |

## 📊 Evaluation Metrics

The model is evaluated using:
- **Confusion Matrix**: True positives, false positives, true negatives, false negatives
- **ROC-AUC**: Area under the Receiver Operating Characteristic curve
- **Precision**: True positives / (True positives + False positives)
- **Recall**: True positives / (True positives + False negatives)
- **F1-Score**: Harmonic mean of precision and recall

## 🎨 Explainability

The Grad-CAM (Gradient-weighted Class Activation Mapping) feature provides visual explanations by:
1. Computing gradients of the output with respect to feature maps
2. Generating heatmaps highlighting important regions
3. Overlaying heatmaps on original images
4. Supporting multi-sample visualization

## 🔄 Data Pipeline

```
MRI Images (Grayscale)
    ↓
Load & Resize (224x224)
    ↓
Normalize (0-1 range)
    ↓
Convert to RGB (3-channel)
    ↓
Data Augmentation
    ↓
Train/Val/Test Split (70/15/15)
    ↓
Model Input
```

## ⚠️ Medical Disclaimer

**IMPORTANT**: This model is for **educational and research purposes only**. 

❌ **DO NOT** use for clinical diagnosis without:
- Professional validation by radiologists
- Regulatory approval (FDA, CE, etc.)
- Clinical trials and validation
- Integration with clinical workflows

This system should only be used as a **supplementary tool** to assist medical professionals, not as a replacement for expert diagnosis.

## 🤝 Contributing

Contributions are welcome! Please:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/improvement`)
3. Commit changes (`git commit -m 'Add improvement'`)
4. Push to branch (`git push origin feature/improvement`)
5. Open a Pull Request

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 👤 Author

**Gayathri Alluri**
- GitHub: [@gayathrialluri](https://github.com/gayathrialluri)
- Email: gayathrivijayalakshmi_alluri@srmap.edu.in

## 🙏 Acknowledgments

- TensorFlow/Keras team for excellent deep learning framework
- VGG16 authors for the pre-trained model
- Streamlit for the beautiful web framework
- OpenCV for image processing utilities

## 📞 Support

For issues, questions, or suggestions:
- Open an [Issue](https://github.com/gayathrialluri/Automated-Brain-Tumor-Detection-Using-Deep-Convolutional-Neural-Networks/issues)
- Email: gayathrivijayalakshmi_alluri@srmap.edu.in

## 📚 References

- Simonyan, K., & Zisserman, A. (2014). Very Deep Convolutional Networks for Large-Scale Image Recognition. arXiv preprint arXiv:1409.1556.
- Selvaraju, R. R., et al. (2016). Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization.
- TensorFlow Documentation: https://www.tensorflow.org/
- Streamlit Documentation: https://docs.streamlit.io/

---

**Made with ❤️ for medical imaging and AI research**
