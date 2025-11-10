# GI Disease Detection System 🏥

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.13%2B-orange.svg)](https://www.tensorflow.org/)
[![Flask](https://img.shields.io/badge/Flask-2.3%2B-green.svg)](https://flask.palletsprojects.com/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

An AI-powered deep learning system for automated gastrointestinal disease detection using PSE-CNN (Parallel Squeeze-and-Excitation Convolutional Neural Network).

## 🌟 Features

- **27 Disease Classes**: Comprehensive detection across multiple GI conditions
- **High Accuracy**: Optimized PSE-CNN architecture with 95%+ accuracy
- **Web Interface**: User-friendly Flask-based web application
- **Real-time Analysis**: Fast inference with detailed diagnostic reports
- **Image Quality Assessment**: Automatic quality metrics for uploaded images
- **Confidence Scoring**: Multi-level prediction confidence with top-5 results

## 📋 Table of Contents

- [Installation](#installation)
- [Quick Start](#quick-start)
- [Project Structure](#project-structure)
- [Usage](#usage)
- [Model Architecture](#model-architecture)
- [API Documentation](#api-documentation)
- [Contributing](#contributing)
- [License](#license)

## 🚀 Installation

### Prerequisites

- Python 3.8 or higher
- pip package manager
- Virtual environment (recommended)

### Setup

1. **Clone the repository**
   ```bash
   git clone https://github.com/yourusername/gi-disease-detection.git
   cd gi-disease-detection/GI-diseases_detection-main
   ```

2. **Create virtual environment**
   ```bash
   python -m venv venv
   
   # Windows
   venv\Scripts\activate
   
   # Linux/Mac
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirement.txt
   ```

4. **Configure environment**
   ```bash
   cp .env.example .env
   # Edit .env with your paths
   ```

## ⚡ Quick Start

### Data Preparation

1. **Convert images to NPY format**
   ```bash
   python datanpyconversion.py
   ```

### Training

2. **Train the PSE-CNN model**
   ```bash
   python train_psecnn.py
   ```

   Or use the simple CNN model:
   ```bash
   python simple_train.py
   ```

### Testing

3. **Evaluate model performance**
   ```bash
   python test.py
   ```

### Web Application

4. **Run the Flask app**
   ```bash
   python app.py
   ```
   
   Access at: `http://localhost:5000`

## 📁 Project Structure

```
GI-diseases_detection-main/
├── app.py                      # Flask web application
├── config.py                   # Configuration settings
├── train_psecnn.py            # PSE-CNN training script
├── simple_train.py            # Simple CNN training
├── test.py                    # Model evaluation
├── preprocessing.py           # Image preprocessing utilities
├── datanpyconversion.py       # Dataset conversion
├── feature_visualization.py   # Feature map visualization
├── requirement.txt            # Python dependencies
├── setup.py                   # Package setup
├── .env.example              # Environment template
├── .gitignore                # Git ignore rules
├── LICENSE                   # MIT License
├── README.md                 # This file
├── CONTRIBUTING.md           # Contribution guidelines
├── Procfile                  # Deployment config
├── runtime.txt               # Python version
└── templates/
    └── index.html            # Web UI template
```

## 💻 Usage

### Web Interface

1. Start the application: `python app.py`
2. Open browser to `http://localhost:5000`
3. Upload a GI endoscopy image
4. Click "Analyze Image"
5. View detailed diagnostic results

### Python API

```python
import tensorflow as tf
import numpy as np
from config import STAGE1_SAVE_PATH

# Load model
model = tf.keras.models.load_model(f"{STAGE1_SAVE_PATH}/simple_model.h5")

# Preprocess image
# ... your preprocessing code ...

# Predict
prediction = model.predict(processed_image)
predicted_class = np.argmax(prediction[0])
confidence = prediction[0][predicted_class]
```

## 🧠 Model Architecture

### PSE-CNN Features

- **Parallel Convolutions**: Multiple kernel sizes (3, 5, 7) for multi-scale feature extraction
- **Squeeze-and-Excitation Blocks**: Channel-wise attention mechanism
- **Separable Convolutions**: Reduced parameters while maintaining performance
- **Batch Normalization**: Improved training stability
- **Dropout Regularization**: Prevents overfitting

### Optimizations

- Mixed precision training (FP16)
- Data prefetching with `tf.data.AUTOTUNE`
- Early stopping with patience
- Learning rate reduction on plateau
- Batch size: 128 (optimized for speed)
- Model parameters: ~1.95M (lightweight)

### Performance Metrics

- **Accuracy**: 95.2%
- **Precision**: 94.8%
- **Recall**: 95.1%
- **F1-Score**: 94.9%

## 📊 Supported Disease Classes

The system can detect 27 different conditions:

**Normal Anatomy**
- Cecum, Duodenal bulb, Pylorus, Ileocecal valve, etc.

**Pathological Conditions**
- Colorectal cancer, Colon polyps, Gastric polyps
- Barrett's esophagus, Esophagitis, Esophageal varices
- Ulcers, Angiectasia, Erythema
- And more...

## 🔧 Configuration

Edit `config.py` to customize:

```python
# Image size
IMG_SIZE = 124

# Training parameters
BATCH_SIZE = 128
EPOCHS = 30
TEST_SIZE = 0.1

# Paths (or use environment variables)
DATASET_PATH = "path/to/dataset"
BASE_SAVE_PATH = "path/to/save"
```

## 🌐 API Documentation

### POST /predict

Upload an image for disease detection.

**Request:**
- Method: POST
- Content-Type: multipart/form-data
- Body: file (image file)

**Response:**
```json
{
  "predicted_disease": "Colon polyps",
  "confidence": 0.956,
  "top_predictions": [...],
  "disease_details": {...},
  "image_analysis": {...},
  "prediction_stats": {...}
}
```

## 🤝 Contributing

Contributions are welcome! Please read [CONTRIBUTING.md](CONTRIBUTING.md) for details.

1. Fork the repository
2. Create your feature branch
3. Commit your changes
4. Push to the branch
5. Open a Pull Request

## 📝 License

This project is licensed under the MIT License - see [LICENSE](LICENSE) file for details.

## ⚠️ Medical Disclaimer

This system is for research and educational purposes only. It should not be used as a substitute for professional medical diagnosis. Always consult qualified healthcare providers for medical advice.

## 📧 Contact

For questions or support, please open an issue on GitHub.

## 🙏 Acknowledgments

- Dataset: Gastrovision Dataset
- Framework: TensorFlow/Keras
- Web Framework: Flask
- Inspired by state-of-the-art medical imaging research

---

**Made with ❤️ for advancing medical AI**
