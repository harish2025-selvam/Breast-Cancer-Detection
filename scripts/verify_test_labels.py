"""
Show detailed predictions to verify if test images are correctly labeled.
"""

import os
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

# Configuration
MODEL_PATH = 'breast_cancer_model.h5'
TEST_IMAGE_DIR = r'test image1\test image'
IMAGE_SIZE = (160, 160)

# Use the current (best-performing) class order
CLASS_NAMES = ['benign', 'malignant', 'normal']

# Load the model
model = load_model(MODEL_PATH)

def preprocess_image(img_path):
    """Load and preprocess image"""
    img = image.load_img(img_path, target_size=IMAGE_SIZE)
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = img_array / 255.0
    return img_array

print("="*100)
print("DETAILED PREDICTION ANALYSIS - VERIFY CORRECT LABELS")
print("="*100)
print(f"\nUsing CLASS_NAMES = {CLASS_NAMES}\n")

# Analyze each image
for true_category in ['benign', 'malignant', 'normal']:
    print(f"\n{'='*100}")
    print(f"{true_category.upper()} IMAGES (from folder)")
    print(f"{'='*100}")
    
    category_path = os.path.join(TEST_IMAGE_DIR, true_category)
    images = sorted([f for f in os.listdir(category_path) 
                     if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
    
    for img_name in images:
        img_path = os.path.join(category_path, img_name)
        img_array = preprocess_image(img_path)
        
        # Get prediction
        raw_predictions = model.predict(img_array, verbose=0)[0]
        predicted_idx = np.argmax(raw_predictions)
        predicted_class = CLASS_NAMES[predicted_idx]
        
        # Check if correct
        is_correct = (predicted_class == true_category)
        status = "✓ CORRECT" if is_correct else "✗ WRONG"
        
        print(f"\n  File: {img_name}")
        print(f"    Folder Label: {true_category}")
        print(f"    Model Prediction: {predicted_class} {status}")
        print(f"    Confidence Scores:")
        for idx, score in enumerate(raw_predictions):
            marker = " ← PREDICTED" if idx == predicted_idx else ""
            print(f"      {CLASS_NAMES[idx]:12}: {score:.6f}{marker}")
        
        # Verdict
        if not is_correct:
            print(f"    🔍 VERDICT: This image might actually be {predicted_class}, not {true_category}")

print("\n" + "="*100)
print("INTERPRETATION")
print("="*100)
print("""
If most predictions show ✓ CORRECT, then the images are labeled correctly and the issue
is that they're from a different dataset distribution than the training data.

If many predictions show ✗ WRONG with HIGH confidence in a different class, then the
image labels in the folders are likely INCORRECT. The true label should be what the
model predicts, not the folder name.

ACTION NEEDED:
1. Review the ✗ WRONG predictions above
2. If the model's prediction makes sense, the folder label is wrong
3. Move misplaced images to the correct folders
""")
