# GI Disease Detection System

An AI-powered deep learning application for automated gastrointestinal disease classification using a PSE-CNN (Parallel Squeeze-and-Excitation CNN) architecture.

## 🚀 Features

* Detection across **27 GI diseases**
* **95%+ accuracy** using optimized PSE-CNN
* Fast Flask-based **web interface** for real-time predictions
* Automatic **image quality analysis**
* **Top-5 confidence scoring** for each prediction

## 📦 Installation

```bash
git clone https://github.com/anujgoyaleng/GI-diseases_detection
cd GI-diseases_detection
python -m venv venv
source venv/bin/activate   # or venv\Scripts\activate (Windows)
pip install -r requirement.txt
```

## ▶️ Quick Start

**Prepare data**

```bash
python datanpyconversion.py
```

**Train model**

```bash
python train_psecnn.py
```

**Evaluate**

```bash
python test.py
```

**Run Web App**

```bash
python app.py
```

Visit: `http://localhost:5000`

## 📁 Project Structure

```
├── app.py                   # Flask app
├── train_psecnn.py          # PSE-CNN training
├── simple_train.py          # Simple CNN model
├── test.py                  # Evaluation script
├── preprocessing.py
├── datanpyconversion.py
├── templates/
└── requirement.txt
```

## 🧠 Model Overview

* Parallel convolution blocks (3×3, 5×5, 7×7)
* Squeeze-and-Excitation attention
* Separable convolutions for efficiency
* ~1.95M parameters
* Achieves **95% accuracy**, **94–95% precision/recall**

## 🌐 API Endpoint

**POST /predict**
Upload an image to receive predicted disease, confidence score, and analysis.

Example response:

```json
{
  "predicted_disease": "Colon polyps",
  "confidence": 0.95,
  "top_predictions": [...]
}
```

## ⚠️ Disclaimer

This system is intended for **research and educational use only** and should not be used for clinical diagnosis.
