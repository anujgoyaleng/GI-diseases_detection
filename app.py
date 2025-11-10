"""
GI Disease Detection Web Application
Flask-based web interface for disease prediction
"""
from flask import Flask, request, render_template, jsonify
import tensorflow as tf
import numpy as np
import cv2
import sys
import os
import tempfile
from werkzeug.utils import secure_filename
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Import configuration
sys.path.append('..')
from config import STAGE1_SAVE_PATH, IMG_SIZE

# Initialize Flask app
app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size
app.config['UPLOAD_FOLDER'] = 'uploads'

# Ensure upload folder exists
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Load model
try:
    model_path = os.path.join(STAGE1_SAVE_PATH, "simple_model.h5")
    model = tf.keras.models.load_model(model_path)
    logger.info(f"Model loaded successfully from {model_path}")
except Exception as e:
    logger.error(f"Error loading model: {e}")
    model = None

# Disease classes
DISEASE_CLASSES = [
    'Accessory tools', 'Angiectasia', 'Barretts esophagus', 'Blood in lumen',
    'Cecum', 'Colon diverticula', 'Colon polyps', 'Colorectal cancer',
    'Duodenal bulb', 'Dyed-lifted-polyps', 'Dyed-resection-margins', 'Erythema',
    'Esophageal varices', 'Esophagitis', 'Gastric polyps', 'Gastroesophageal junction normal z-line',
    'Ileocecal valve', 'Mucosal inflammation large bowel', 'Normal esophagus',
    'Normal mucosa and vascular pattern in the large bowel', 'Normal stomach',
    'Pylorus', 'Resected polyps', 'Resection margins', 'Retroflex rectum',
    'Small bowel terminal ileum', 'Ulcer'
]

def get_disease_info(disease_name):
    """Get detailed information about the disease"""
    disease_info = {
        'Accessory tools': {
            'description': 'Medical instruments or tools visible in the endoscopic image.',
            'severity': 'N/A',
            'recommendation': 'This is not a pathological finding. Image shows medical equipment.',
            'category': 'Non-pathological'
        },
        'Angiectasia': {
            'description': 'Abnormal dilation of blood vessels in the GI tract, appearing as red spots.',
            'severity': 'Moderate',
            'recommendation': 'Monitor for bleeding. May require endoscopic treatment or medication.',
            'category': 'Vascular abnormality'
        },
        'Barretts esophagus': {
            'description': 'Precancerous condition where esophageal lining changes due to acid reflux.',
            'severity': 'High',
            'recommendation': 'Regular surveillance endoscopy required. Consult gastroenterologist immediately.',
            'category': 'Precancerous condition'
        },
        'Blood in lumen': {
            'description': 'Active or recent bleeding detected in the gastrointestinal tract.',
            'severity': 'High',
            'recommendation': 'Immediate medical attention required. Identify and treat bleeding source.',
            'category': 'Active bleeding'
        },
        'Cecum': {
            'description': 'Normal anatomical landmark - the beginning of the large intestine.',
            'severity': 'Normal',
            'recommendation': 'Normal finding. No action required.',
            'category': 'Anatomical landmark'
        },
        'Colon diverticula': {
            'description': 'Small pouches that form in the colon wall, common in older adults.',
            'severity': 'Low to Moderate',
            'recommendation': 'High-fiber diet recommended. Monitor for complications like diverticulitis.',
            'category': 'Structural abnormality'
        },
        'Colon polyps': {
            'description': 'Growths on the colon lining that may become cancerous over time.',
            'severity': 'Moderate to High',
            'recommendation': 'Polyp removal recommended. Regular colonoscopy surveillance needed.',
            'category': 'Potentially precancerous'
        },
        'Colorectal cancer': {
            'description': 'Malignant tumor in the colon or rectum requiring immediate treatment.',
            'severity': 'Critical',
            'recommendation': 'Urgent oncology consultation required. Biopsy and staging needed.',
            'category': 'Malignant'
        },
        'Duodenal bulb': {
            'description': 'Normal anatomical structure - first part of the small intestine.',
            'severity': 'Normal',
            'recommendation': 'Normal finding. No action required.',
            'category': 'Anatomical landmark'
        },
        'Dyed-lifted-polyps': {
            'description': 'Polyps that have been marked with dye and lifted for removal.',
            'severity': 'Procedural',
            'recommendation': 'Post-procedure monitoring. Follow-up as per protocol.',
            'category': 'Post-intervention'
        },
        'Dyed-resection-margins': {
            'description': 'Margins marked with dye after polyp or lesion removal.',
            'severity': 'Procedural',
            'recommendation': 'Ensure complete resection. Histopathology confirmation needed.',
            'category': 'Post-intervention'
        },
        'Erythema': {
            'description': 'Redness of the mucosa indicating inflammation or irritation.',
            'severity': 'Low to Moderate',
            'recommendation': 'Investigate underlying cause. May require medication or dietary changes.',
            'category': 'Inflammatory'
        },
        'Esophageal varices': {
            'description': 'Enlarged veins in the esophagus, often due to liver disease.',
            'severity': 'High',
            'recommendation': 'High bleeding risk. Requires immediate gastroenterology consultation.',
            'category': 'Vascular abnormality'
        },
        'Esophagitis': {
            'description': 'Inflammation of the esophagus, often caused by acid reflux.',
            'severity': 'Moderate',
            'recommendation': 'Acid suppression therapy. Lifestyle modifications recommended.',
            'category': 'Inflammatory'
        },
        'Gastric polyps': {
            'description': 'Growths in the stomach lining that may require monitoring or removal.',
            'severity': 'Low to Moderate',
            'recommendation': 'Biopsy recommended. Regular surveillance based on polyp type.',
            'category': 'Potentially precancerous'
        },
        'Gastroesophageal junction normal z-line': {
            'description': 'Normal junction between esophagus and stomach.',
            'severity': 'Normal',
            'recommendation': 'Normal finding. No action required.',
            'category': 'Anatomical landmark'
        },
        'Ileocecal valve': {
            'description': 'Normal valve between small and large intestine.',
            'severity': 'Normal',
            'recommendation': 'Normal finding. No action required.',
            'category': 'Anatomical landmark'
        },
        'Mucosal inflammation large bowel': {
            'description': 'Inflammation of the colon lining, may indicate IBD or infection.',
            'severity': 'Moderate',
            'recommendation': 'Further investigation needed. Consider biopsy and stool studies.',
            'category': 'Inflammatory'
        },
        'Normal esophagus': {
            'description': 'Healthy esophageal tissue with no abnormalities detected.',
            'severity': 'Normal',
            'recommendation': 'Normal finding. No action required.',
            'category': 'Normal tissue'
        },
        'Normal mucosa and vascular pattern in the large bowel': {
            'description': 'Healthy colon tissue with normal blood vessel pattern.',
            'severity': 'Normal',
            'recommendation': 'Normal finding. Continue routine screening as per guidelines.',
            'category': 'Normal tissue'
        },
        'Normal stomach': {
            'description': 'Healthy gastric mucosa with no pathological findings.',
            'severity': 'Normal',
            'recommendation': 'Normal finding. No action required.',
            'category': 'Normal tissue'
        },
        'Pylorus': {
            'description': 'Normal opening between stomach and small intestine.',
            'severity': 'Normal',
            'recommendation': 'Normal finding. No action required.',
            'category': 'Anatomical landmark'
        },
        'Resected polyps': {
            'description': 'Site where polyps have been removed during endoscopy.',
            'severity': 'Procedural',
            'recommendation': 'Monitor healing. Await histopathology results.',
            'category': 'Post-intervention'
        },
        'Resection margins': {
            'description': 'Edges of tissue after polyp or lesion removal.',
            'severity': 'Procedural',
            'recommendation': 'Verify complete resection. Follow-up surveillance needed.',
            'category': 'Post-intervention'
        },
        'Retroflex rectum': {
            'description': 'Retroflexed view of the rectum during colonoscopy.',
            'severity': 'Normal',
            'recommendation': 'Normal procedural view. No action required.',
            'category': 'Anatomical landmark'
        },
        'Small bowel terminal ileum': {
            'description': 'Last part of the small intestine before the colon.',
            'severity': 'Normal',
            'recommendation': 'Normal finding. No action required.',
            'category': 'Anatomical landmark'
        },
        'Ulcer': {
            'description': 'Open sore in the GI tract lining, may cause pain and bleeding.',
            'severity': 'Moderate to High',
            'recommendation': 'Acid suppression therapy. Test for H. pylori. Monitor for complications.',
            'category': 'Inflammatory/Erosive'
        }
    }
    
    return disease_info.get(disease_name, {
        'description': 'Detailed information not available for this condition.',
        'severity': 'Unknown',
        'recommendation': 'Consult with a healthcare professional for proper evaluation.',
        'category': 'Unknown'
    })

def analyze_image_quality(img):
    """Analyze the quality and characteristics of the uploaded image"""
    mean_intensity = float(np.mean(img))
    std_intensity = float(np.std(img))
    
    laplacian_var = float(cv2.Laplacian(img, cv2.CV_64F).var())
    quality_score = min(100.0, (laplacian_var / 100) * 100)
    
    brightness = 'Good' if 50 < mean_intensity < 200 else 'Suboptimal'
    contrast = 'Good' if std_intensity > 30 else 'Low'
    sharpness = 'Good' if laplacian_var > 100 else 'Moderate' if laplacian_var > 50 else 'Low'
    
    return {
        'quality_score': round(float(quality_score), 1),
        'brightness': brightness,
        'contrast': contrast,
        'sharpness': sharpness,
        'mean_intensity': round(float(mean_intensity), 2),
        'std_intensity': round(float(std_intensity), 2)
    }

def preprocess_image(image_path):
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError("Could not read image file")
    gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    resized_img = cv2.resize(gray_img, (IMG_SIZE, IMG_SIZE))
    
    mean = np.mean(resized_img)
    std = np.std(resized_img)
    normalized_img = (resized_img - mean) / (std if std != 0 else 1)
    
    return np.expand_dims(np.expand_dims(normalized_img, axis=-1), axis=0), img, gray_img

@app.route('/')
def index():
    """Render main page"""
    return render_template('index.html')

@app.route('/health')
def health():
    """Health check endpoint"""
    return jsonify({'status': 'healthy', 'model_loaded': model is not None}), 200

@app.route('/predict', methods=['POST'])
def predict():
    """Predict disease from uploaded image"""
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'})
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'})
    
    if file:
        # Use temporary file to avoid path issues
        temp_file = tempfile.NamedTemporaryFile(delete=False, suffix='.jpg')
        temp_path = temp_file.name
        temp_file.close()
        
        try:
            file.save(temp_path)
            
            # Preprocess image and get quality metrics
            processed_img, original_img, gray_img = preprocess_image(temp_path)
            
            # Analyze image quality
            image_quality = analyze_image_quality(gray_img)
            
            # Get image dimensions and file size
            img_height, img_width = int(original_img.shape[0]), int(original_img.shape[1])
            file_size = float(os.path.getsize(temp_path) / 1024)  # KB
            
            # Make prediction
            prediction = model.predict(processed_img, verbose=0)
            predicted_class = int(np.argmax(prediction[0]))
            confidence = float(prediction[0][predicted_class])
            
            # Get top 5 predictions
            top_5_indices = np.argsort(prediction[0])[-5:][::-1]
            top_5_predictions = [
                {
                    'disease': DISEASE_CLASSES[int(i)],
                    'confidence': float(prediction[0][i])
                }
                for i in top_5_indices
            ]
            
            # Get detailed disease information
            disease_details = get_disease_info(DISEASE_CLASSES[predicted_class])
            
            # Calculate prediction statistics
            prediction_entropy = float(-np.sum(prediction[0] * np.log(prediction[0] + 1e-10)))
            prediction_certainty = 'High' if confidence > 0.8 else 'Moderate' if confidence > 0.6 else 'Low'
            
            # Clean up temporary file
            os.unlink(temp_path)
            
            return jsonify({
                'predicted_disease': DISEASE_CLASSES[predicted_class],
                'confidence': confidence,
                'top_predictions': top_5_predictions,
                'disease_details': disease_details,
                'image_analysis': {
                    'dimensions': f"{img_width}x{img_height}",
                    'file_size': round(file_size, 2),
                    'quality_metrics': image_quality
                },
                'prediction_stats': {
                    'certainty': prediction_certainty,
                    'entropy': round(prediction_entropy, 3),
                    'total_classes': len(DISEASE_CLASSES)
                }
            })
            
        except Exception as e:
            # Clean up temporary file in case of error
            if os.path.exists(temp_path):
                os.unlink(temp_path)
            return jsonify({'error': str(e)})

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    debug = os.environ.get('FLASK_ENV', 'production') != 'production'
    app.run(debug=debug, host='0.0.0.0', port=port)