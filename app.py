"""
Flask Backend API for Breast Cancer Detection Model
Handles image upload, preprocessing, and prediction
"""

from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import numpy as np
import tensorflow as tf
from tensorflow import keras
from PIL import Image
import io
import os
from werkzeug.utils import secure_filename

app = Flask(__name__, template_folder='templates', static_folder='static')
CORS(app)

# Configuration
UPLOAD_FOLDER = 'uploads'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif'}
MAX_FILE_SIZE = 16 * 1024 * 1024  # 16MB

if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = MAX_FILE_SIZE

# Load the pre-trained 3-class cancer detection model
try:
    MODEL_PATH = os.path.join('models', 'breast_cancer_model.h5')
    model = keras.models.load_model(MODEL_PATH)
    print(f"✅ 3-Class Cancer Detection Model loaded from {MODEL_PATH}")
except Exception as e:
    print(f"❌ Error loading cancer detection model: {e}")
    model = None

# Load the binary medical image validator
validator_model = None
try:
    # Check for existing validator models (from your notebook training)
    validator_paths = [
        os.path.join('models', 'medical_validator_checkpoint.h5'),
        os.path.join('models', 'medical_validator.h5'),
        os.path.join('models', 'medical_validator.keras')
    ]
    
    for validator_path in validator_paths:
        if os.path.exists(validator_path):
            validator_model = keras.models.load_model(validator_path)
            print(f"✅ Binary Medical Validator Model loaded from {validator_path}")
            break
    
    if validator_model is None:
        print(f"⚠️  Medical validator model not found in expected paths")
        print("   Proceeding without image validation (all images will be processed)")
except Exception as e:
    print(f"⚠️  Error loading medical validator: {e}")
    print("   Proceeding without image validation")

# Class names for predictions
# IMPORTANT: This MUST match the order from train_generator.class_indices in notebook
# Updated for merged dataset training: ['benign', 'malignant', 'normal']
# The retrained model learned with correct spelling from BUSI dataset
CLASS_NAMES = ['benign', 'malignant', 'normal']
IMAGE_SIZE = (160, 160)

def allowed_file(filename):
    """Check if file extension is allowed"""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def preprocess_image(image_path):
    """Load and preprocess image for model prediction - matches notebook preprocessing"""
    try:
        # Load image exactly as done in the training notebook
        img = Image.open(image_path).convert('RGB')
        
        # Validate image dimensions (medical images should be reasonable size)
        width, height = img.size
        if width < 30 or height < 30:
            raise Exception("Image is too small for medical analysis.")
        if width > 8000 or height > 8000:
            raise Exception("Image is too large. Maximum size exceeded.")
        
        # Resize to model input size - EXACTLY as in notebook
        img = img.resize(IMAGE_SIZE, Image.Resampling.LANCZOS)
        
        # Convert to array and normalize - EXACTLY as in notebook
        img_array = np.array(img) / 255.0
        
        # Minimal validation: only reject completely blank/black images
        mean_intensity = np.mean(img_array)
        if mean_intensity < 0.02:  # Nearly completely black
            raise Exception("Image appears to be blank or nearly completely black.")
        
        # Add batch dimension
        img_array = np.expand_dims(img_array, axis=0)
        
        return img_array
    except Exception as e:
        raise Exception(f"Image validation error: {str(e)}")

def validate_medical_image(image_path):
    """
    Validate if image is medical (mammogram/ultrasound) or non-medical
    Uses binary classifier + fallback checks
    Returns: (is_medical: bool, confidence: float, message: str)
    
    0.0-0.5 = non-medical (invalid)
    0.5-1.0 = medical (valid)
    """
    if validator_model is None:
        # If validator not available, allow all images
        return True, 1.0, "Validation skipped - validator not available"
    
    try:
        img = Image.open(image_path).convert('RGB')
        img = img.resize(IMAGE_SIZE, Image.Resampling.LANCZOS)
        img_array = np.array(img) / 255.0
        
        # Fallback check 1: Image should have reasonable contrast (medical images have structure)
        # Calculate standard deviation across channels
        std_dev = np.std(img_array)
        if std_dev < 0.05:  # Very uniform image = non-medical
            return False, 0.0, "Invalid image - Image lacks medical imaging characteristics (too uniform)"
        
        img_array = np.expand_dims(img_array, axis=0)
        
        # Get validation prediction (binary: 0=non-medical, 1=medical)
        validation_pred = float(validator_model.predict(img_array, verbose=0)[0][0])
        
        # IMPORTANT: Use a STRICT threshold (0.6 instead of 0.5) to be more conservative
        VALIDATION_THRESHOLD = 0.6
        is_medical = validation_pred > VALIDATION_THRESHOLD
        
        print(f"\n=== MEDICAL IMAGE VALIDATION ===")
        print(f"Validation Score: {validation_pred:.4f}")
        print(f"Threshold: {VALIDATION_THRESHOLD}")
        print(f"Is Medical: {is_medical}")
        print(f"Std Dev (contrast): {std_dev:.4f}")
        print(f"Medical Confidence: {validation_pred * 100:.2f}%")
        print("================================\n")
        
        if is_medical:
            return True, validation_pred, "✓ Valid medical image (mammogram/ultrasound)"
        else:
            confidence_text = f"{validation_pred * 100:.1f}%" if validation_pred < VALIDATION_THRESHOLD else "Unknown"
            return False, 1.0 - validation_pred, f"✗ Invalid image - Not recognized as a medical image. Please upload a mammogram or ultrasound image."
    
    except Exception as e:
        print(f"Validation error: {str(e)}")
        # On error, allow image to proceed (fail-open approach)
        return True, 0.5, f"Validation error (proceeding): {str(e)}"

@app.route('/')
def index():
    """Serve the main HTML page"""
    return render_template('index.html')

@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'model_loaded': model is not None,
        'classes': CLASS_NAMES
    }), 200

@app.route('/api/predict', methods=['POST'])
def predict():
    """
    Handle image upload and return prediction
    Expected: multipart/form-data with 'file' key
    
    Process:
    1. Validate medical image (binary classifier)
    2. If medical, proceed to 3-class cancer detection
    3. If non-medical, return error
    """
    
    # Validate model is loaded
    if model is None:
        return jsonify({'error': 'Cancer detection model not loaded'}), 500
    
    # Check if file is in request
    if 'file' not in request.files:
        return jsonify({'error': 'No file provided'}), 400
    
    file = request.files['file']
    
    # Check if file is selected
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    # Validate file type
    if not allowed_file(file.filename):
        return jsonify({
            'error': f'Invalid file type. Allowed types: {", ".join(ALLOWED_EXTENSIONS)}'
        }), 400
    
    file_path = None
    try:
        # Read file into memory
        filename = secure_filename(file.filename)
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(file_path)
        
        # STEP 1: Validate if image is medical (mammogram/ultrasound)
        is_medical, val_confidence, val_message = validate_medical_image(file_path)
        
        if not is_medical:
            print(f"❌ Non-medical image rejected: {val_message}")
            return jsonify({
                'success': False,
                'error': 'INVALID_IMAGE',
                'message': val_message,
                'details': 'Please upload a valid medical image (mammogram or ultrasound)'
            }), 400
        
        print(f"✅ Medical image validated: {val_message}")
        
        # STEP 2: Preprocess image for cancer detection
        img_array = preprocess_image(file_path)
        
        # STEP 3: Make cancer detection prediction
        predictions = model.predict(img_array, verbose=0)
        pred_class_idx = np.argmax(predictions[0])
        confidence = float(predictions[0][pred_class_idx])
        
        # Log prediction for debugging
        print(f"\n=== CANCER DETECTION PREDICTION ===")
        print(f"File: {filename}")
        print(f"Raw predictions: {predictions[0]}")
        print(f"Predicted index: {pred_class_idx}")
        print(f"Confidence: {confidence}")
        for i, class_name in enumerate(CLASS_NAMES):
            print(f"  {class_name}: {predictions[0][i]:.4f}")
        print(f"Selected class: {CLASS_NAMES[pred_class_idx]}")
        print("===================================\n")
        
        # Prepare response
        response = {
            'success': True,
            'prediction': CLASS_NAMES[pred_class_idx],
            'confidence': round(confidence * 100, 2),
            'all_predictions': {
                CLASS_NAMES[i]: round(float(predictions[0][i]) * 100, 2)
                for i in range(len(CLASS_NAMES))
            },
            'filename': filename,
            'validation': {
                'is_medical': is_medical,
                'medical_confidence': round(val_confidence * 100, 2),
                'validation_message': val_message
            },
            'debug': {
                'predicted_index': int(pred_class_idx),
                'class_names': CLASS_NAMES
            }
        }
        
        return jsonify(response), 200
        
    except Exception as e:
        print(f"❌ Prediction error: {str(e)}")
        return jsonify({'error': f'Prediction error: {str(e)}'}), 500
    finally:
        # Cleanup uploaded file
        if file_path and os.path.exists(file_path):
            try:
                os.remove(file_path)
            except:
                pass

@app.route('/api/info', methods=['GET'])
def get_info():
    """Get model and application information"""
    return jsonify({
        'app_name': 'Breast Cancer Detection System',
        'version': '1.0.0',
        'model': 'CNN + Transformer Hybrid Model',
        'classes': CLASS_NAMES,
        'image_size': IMAGE_SIZE,
        'description': 'Classifies mammogram images as benign, malignant, or normal',
        'class_mapping': {i: name for i, name in enumerate(CLASS_NAMES)}
    }), 200

@app.route('/report', methods=['GET'])
def show_report():
    """Display detailed analysis report"""
    return render_template('report.html')

if __name__ == '__main__':
    # Run with debug=False for production
    app.run(debug=True, host='0.0.0.0', port=5000)
