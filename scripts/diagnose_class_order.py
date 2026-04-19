"""
Diagnostic script to determine the correct class order for the trained model.
This tests the model against known test images to figure out the class mapping.
"""

import os
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from pathlib import Path

# Configuration
MODEL_PATH = 'breast_cancer_model.h5'
TEST_IMAGE_DIR = r'test image1\test image'
IMAGE_SIZE = (160, 160)

# Load the model
print("Loading trained model...")
try:
    model = load_model(MODEL_PATH)
    print(f"✓ Model loaded successfully")
except Exception as e:
    print(f"✗ Error loading model: {e}")
    exit(1)

def preprocess_image(img_path):
    """Load and preprocess an image for model prediction."""
    try:
        img = image.load_img(img_path, target_size=IMAGE_SIZE)
        img_array = image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)
        img_array = img_array / 255.0  # Normalize to [0, 1]
        return img_array
    except Exception as e:
        print(f"  Error loading image {img_path}: {e}")
        return None

def test_category(category_name, category_path, num_samples=3):
    """Test images from a specific category."""
    print(f"\n{'='*70}")
    print(f"Testing {category_name.upper()} images")
    print(f"{'='*70}")
    
    images = [f for f in os.listdir(category_path) 
              if f.lower().endswith(('.png', '.jpg', '.jpeg'))][:num_samples]
    
    if not images:
        print(f"No images found in {category_path}")
        return
    
    predictions_by_index = {0: 0, 1: 0, 2: 0}  # Count predictions per index
    
    for img_name in images:
        img_path = os.path.join(category_path, img_name)
        img_array = preprocess_image(img_path)
        
        if img_array is None:
            continue
        
        # Get predictions
        raw_predictions = model.predict(img_array, verbose=0)[0]
        predicted_index = np.argmax(raw_predictions)
        confidence = raw_predictions[predicted_index]
        
        # Track
        predictions_by_index[predicted_index] += 1
        
        print(f"\nImage: {img_name}")
        print(f"  Raw predictions: {raw_predictions}")
        print(f"  Predicted index: {predicted_index} (confidence: {confidence:.4f})")
        print(f"  All scores: [0]={raw_predictions[0]:.4f}, [1]={raw_predictions[1]:.4f}, [2]={raw_predictions[2]:.4f}")
    
    print(f"\nSummary for {category_name}:")
    print(f"  Most common prediction index: {max(predictions_by_index, key=predictions_by_index.get)}")
    print(f"  Prediction distribution: {predictions_by_index}")
    return predictions_by_index

# Test all categories
num_samples = 100  # Test as many as available
print(f"\nTesting model with up to {num_samples} samples per category...\n")

results = {}
for category in ['benign', 'malignant', 'normal']:
    category_path = os.path.join(TEST_IMAGE_DIR, category)
    if os.path.exists(category_path):
        results[category] = test_category(category, category_path, num_samples)
    else:
        print(f"✗ Category directory not found: {category_path}")

# Analyze results and suggest class order
print(f"\n{'='*70}")
print("ANALYSIS & RECOMMENDATION")
print(f"{'='*70}")

print("\nPrediction mapping (what index predicts each class):")
for category, pred_dist in results.items():
    if pred_dist:
        most_common_idx = max(pred_dist, key=pred_dist.get)
        print(f"  {category:12} -> appears to be index {most_common_idx}")

# Suggest the class order
print("\nSuggested CLASS_NAMES array for app.py:")
class_order = [None, None, None]
for category, pred_dist in results.items():
    if pred_dist:
        most_common_idx = max(pred_dist, key=pred_dist.get)
        class_order[most_common_idx] = category

suggested_order = [c for c in class_order if c is not None]
print(f"  CLASS_NAMES = {suggested_order}")

if len(suggested_order) == 3:
    print("\nExpected correct mapping:")
    print(f"  Index 0 -> {suggested_order[0]}")
    print(f"  Index 1 -> {suggested_order[1]}")
    print(f"  Index 2 -> {suggested_order[2]}")
else:
    print("\n⚠ WARNING: Could not determine clear mapping. Showing actual results:")
    print(f"  Class order mapping: {class_order}")

print("\n" + "="*70)
print("UPDATE app.py with the suggested CLASS_NAMES array above!")
print("="*70)
