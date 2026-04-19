"""
Improved diagnostic script that analyzes confidence scores.
"""

import os
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

# Configuration
MODEL_PATH = 'breast_cancer_model.h5'
TEST_IMAGE_DIR = r'test image1\test image'
IMAGE_SIZE = (160, 160)

# Load the model
print("Loading trained model...")
try:
    model = load_model(MODEL_PATH)
    print(f"✓ Model loaded successfully\n")
except Exception as e:
    print(f"✗ Error loading model: {e}")
    exit(1)

def preprocess_image(img_path):
    """Load and preprocess an image for model prediction."""
    try:
        img = image.load_img(img_path, target_size=IMAGE_SIZE)
        img_array = image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)
        img_array = img_array / 255.0
        return img_array
    except Exception as e:
        print(f"Error loading image {img_path}: {e}")
        return None

# Test each category
print("="*80)
print("DETAILED PREDICTION ANALYSIS")
print("="*80)

all_predictions = {}

for category in ['benign', 'malignant', 'normal']:
    print(f"\n{category.upper()} IMAGES:")
    print("-" * 80)
    
    category_path = os.path.join(TEST_IMAGE_DIR, category)
    if not os.path.exists(category_path):
        print(f"Directory not found: {category_path}")
        continue
    
    images = [f for f in os.listdir(category_path) 
              if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    
    all_predictions[category] = {0: [], 1: [], 2: []}
    
    for img_name in images:
        img_path = os.path.join(category_path, img_name)
        img_array = preprocess_image(img_path)
        
        if img_array is None:
            continue
        
        raw_predictions = model.predict(img_array, verbose=0)[0]
        
        print(f"\n  File: {img_name}")
        print(f"    Index 0 (score): {raw_predictions[0]:.6f}")
        print(f"    Index 1 (score): {raw_predictions[1]:.6f}")
        print(f"    Index 2 (score): {raw_predictions[2]:.6f}")
        print(f"    → Predicted: Index {np.argmax(raw_predictions)}")
        
        # Store for analysis
        for idx in range(3):
            all_predictions[category][idx].append(raw_predictions[idx])

# Analysis
print("\n" + "="*80)
print("ANALYSIS & MAPPING")
print("="*80)

print("\nAverage scores per class across all images in that category:")
for category, scores_dict in all_predictions.items():
    print(f"\n{category.upper()}:")
    for idx in range(3):
        avg_score = np.mean(scores_dict[idx]) if scores_dict[idx] else 0
        print(f"  Index {idx}: {avg_score:.6f}")
    
    # Which index has highest average for this class?
    max_idx = max(range(3), key=lambda i: np.mean(scores_dict[i]) if scores_dict[i] else 0)
    print(f"  → Highest avg score at Index {max_idx}")

print("\n" + "="*80)
print("INFERENCE: Class Order Mapping")
print("="*80)

# Determine mapping by looking at which index is strongest for each class
mapping = {}
for idx in range(3):
    class_scores = {}
    for category in ['benign', 'malignant', 'normal']:
        avg = np.mean(all_predictions[category][idx]) if all_predictions[category][idx] else 0
        class_scores[category] = avg
    
    strongest = max(class_scores, key=class_scores.get)
    mapping[idx] = strongest
    print(f"Index {idx} → strongest for {strongest.upper()} (avg score: {class_scores[strongest]:.6f})")

# Create suggested CLASS_NAMES
class_names = [mapping[i] for i in range(3)]
print(f"\n✓ RECOMMENDED CLASS_NAMES for app.py:")
print(f"  CLASS_NAMES = {class_names}")

print("\n" + "="*80)
print("UPDATE app.py line with CLASS_NAMES")
print("="*80)
