"""
Verification script to test predictions with the corrected CLASS_NAMES
"""

import os
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

# Configuration
MODEL_PATH = 'breast_cancer_model.h5'
TEST_IMAGE_DIR = r'test image1\test image'
IMAGE_SIZE = (160, 160)

# UPDATED CLASS_NAMES (from diagnostic analysis)
CLASS_NAMES = ['benign', 'malignant', 'normal']

print("="*80)
print("VERIFICATION: Testing with Corrected CLASS_NAMES")
print("="*80)
print(f"\nCLASS_NAMES = {CLASS_NAMES}\n")

# Load the model
model = load_model(MODEL_PATH)

def preprocess_image(img_path):
    """Load and preprocess image"""
    img = image.load_img(img_path, target_size=IMAGE_SIZE)
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = img_array / 255.0
    return img_array

# Test each image
results = {}
for category in ['benign', 'malignant', 'normal']:
    print(f"\n{category.upper()} PREDICTIONS:")
    print("-" * 80)
    
    category_path = os.path.join(TEST_IMAGE_DIR, category)
    images = sorted([f for f in os.listdir(category_path) 
                     if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
    
    correct = 0
    for img_name in images:
        img_path = os.path.join(category_path, img_name)
        img_array = preprocess_image(img_path)
        
        # Get prediction
        raw_predictions = model.predict(img_array, verbose=0)[0]
        predicted_idx = np.argmax(raw_predictions)
        predicted_class = CLASS_NAMES[predicted_idx]
        confidence = raw_predictions[predicted_idx]
        
        # Check if correct
        is_correct = (predicted_class == category)
        correct += int(is_correct)
        
        status = "✓ CORRECT" if is_correct else "✗ WRONG"
        print(f"  {img_name[:40]:40} → {predicted_class:10} ({confidence:.4f}) {status}")
    
    accuracy = (correct / len(images)) * 100 if images else 0
    results[category] = accuracy
    print(f"  Accuracy: {correct}/{len(images)} ({accuracy:.1f}%)")

# Summary
print("\n" + "="*80)
print("SUMMARY")
print("="*80)
total_images = sum(len([f for f in os.listdir(os.path.join(TEST_IMAGE_DIR, c)) 
                        if f.lower().endswith(('.png', '.jpg', '.jpeg'))]) 
                   for c in ['benign', 'malignant', 'normal'])
correct_predictions = sum(results[c] / 100 * 2 for c in results)  # 2 images each

for cat, acc in results.items():
    print(f"  {cat:10} → {acc:.1f}%")

overall = (correct_predictions / total_images) * 100
print(f"\n  OVERALL ACCURACY: {overall:.1f}% ({int(correct_predictions)}/{int(total_images)} correct)")

if overall == 100:
    print("\n✓ All predictions are now CORRECT!")
    print("✓ CLASS_NAMES has been properly configured!")
else:
    print(f"\n⚠ Still {100 - overall:.1f}% incorrect predictions")
