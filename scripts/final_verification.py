"""
Final verification - test the model with the corrected CLASS_NAMES
"""

import os
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

# Configuration
MODEL_PATH = 'breast_cancer_model.h5'
MAMMO_DATASET_DIR = r'mammo dataset'
IMAGE_SIZE = (160, 160)

# CORRECTED CLASS_NAMES
CLASS_NAMES = ['benign', 'malignent', 'normal']

print("Loading model...")
model = load_model(MODEL_PATH)
print("✓ Model loaded with CORRECTED CLASS_NAMES\n")

def preprocess_image(img_path):
    """Load and preprocess image"""
    img = image.load_img(img_path, target_size=IMAGE_SIZE)
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = img_array / 255.0
    return img_array

print("="*100)
print("FINAL VERIFICATION - Testing with Corrected CLASS_NAMES")
print("="*100)
print(f"\nCLASS_NAMES = {CLASS_NAMES}\n")

total_correct = 0
total_images = 0

# Test each category
for category in ['benign', 'malignent', 'normal']:
    category_path = os.path.join(MAMMO_DATASET_DIR, category)
    
    if not os.path.exists(category_path):
        print(f"⚠️  Folder not found: {category_path}")
        continue
    
    print(f"\n{category.upper()} IMAGES:")
    print("-" * 100)
    
    images = sorted([f for f in os.listdir(category_path) 
                     if f.lower().endswith(('.png', '.jpg', '.jpeg'))])[:5]
    
    correct_in_category = 0
    
    for idx, img_name in enumerate(images, 1):
        img_path = os.path.join(category_path, img_name)
        img_array = preprocess_image(img_path)
        
        # Get prediction
        raw_predictions = model.predict(img_array, verbose=0)[0]
        predicted_idx = np.argmax(raw_predictions)
        predicted_class = CLASS_NAMES[predicted_idx]
        confidence = raw_predictions[predicted_idx]
        
        # Check if correct
        is_correct = (predicted_class == category)
        correct_in_category += int(is_correct)
        total_correct += int(is_correct)
        total_images += 1
        
        status = "✓ CORRECT" if is_correct else "✗ WRONG"
        print(f"  {idx}. {img_name[:40]:40} → {predicted_class:10} ({confidence:.4f}) {status}")
    
    accuracy = (correct_in_category / len(images)) * 100
    print(f"  Category Accuracy: {correct_in_category}/{len(images)} = {accuracy:.1f}%")

print("\n" + "="*100)
print("FINAL RESULT")
print("="*100)
overall_accuracy = (total_correct / total_images * 100) if total_images > 0 else 0
print(f"\nOverall Accuracy: {overall_accuracy:.1f}% ({total_correct}/{total_images} correct)")

if overall_accuracy > 90:
    print("\n✅ SUCCESS! The frontend will now predict correctly!")
    print("✅ The CLASS_NAMES has been fixed to match the notebook training!")
else:
    print(f"\n⚠️  Accuracy is {overall_accuracy:.1f}% - might need further investigation")
