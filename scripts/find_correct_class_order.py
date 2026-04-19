"""
Brute force test of all 6 possible class orderings to find the correct one.
"""

import os
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from itertools import permutations

# Configuration
MODEL_PATH = 'breast_cancer_model.h5'
TEST_IMAGE_DIR = r'test image1\test image'
IMAGE_SIZE = (160, 160)

# Load the model
print("Loading trained model...")
model = load_model(MODEL_PATH)
print("✓ Model loaded\n")

def preprocess_image(img_path):
    """Load and preprocess image"""
    try:
        img = image.load_img(img_path, target_size=IMAGE_SIZE)
        img_array = image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)
        img_array = img_array / 255.0
        return img_array
    except:
        return None

# Collect all test images with their true labels
test_images = {}
for category in ['benign', 'malignant', 'normal']:
    category_path = os.path.join(TEST_IMAGE_DIR, category)
    test_images[category] = [
        os.path.join(category_path, f)
        for f in os.listdir(category_path)
        if f.lower().endswith(('.png', '.jpg', '.jpeg'))
    ]

print(f"Test images found:")
for cat, imgs in test_images.items():
    print(f"  {cat}: {len(imgs)} images")
print()

# Try all possible orderings
class_names_base = ['benign', 'malignant', 'normal']
best_accuracy = 0
best_order = None
results = []

print("="*80)
print("TESTING ALL POSSIBLE CLASS ORDERINGS")
print("="*80)

for order in permutations(class_names_base):
    CLASS_NAMES = list(order)
    
    # Test this ordering
    correct = 0
    total = 0
    
    for true_class, image_paths in test_images.items():
        for img_path in image_paths:
            img_array = preprocess_image(img_path)
            if img_array is None:
                continue
            
            # Get prediction
            raw_predictions = model.predict(img_array, verbose=0)[0]
            predicted_idx = np.argmax(raw_predictions)
            predicted_class = CLASS_NAMES[predicted_idx]
            confidence = raw_predictions[predicted_idx]
            
            total += 1
            if predicted_class == true_class:
                correct += 1
    
    accuracy = (correct / total * 100) if total > 0 else 0
    results.append((accuracy, CLASS_NAMES, correct, total))
    
    status = "✓✓✓" if accuracy == 100 else "✗" if accuracy < 50 else "~"
    print(f"{status} {CLASS_NAMES} → {accuracy:.1f}% ({correct}/{total} correct)")

print("\n" + "="*80)
print("RESULTS RANKED BY ACCURACY")
print("="*80)

results.sort(reverse=True, key=lambda x: x[0])

for idx, (accuracy, class_names, correct, total) in enumerate(results, 1):
    print(f"{idx}. {class_names} → {accuracy:.1f}% ({correct}/{total})")
    if accuracy == 100:
        print(f"\n🎯 FOUND IT! Use this CLASS_NAMES:")
        print(f"   CLASS_NAMES = {class_names}")

# Check if any ordering gives 100%
best_accuracy, best_order, correct, total = results[0]
if best_accuracy == 100:
    print(f"\n✅ SUCCESS! All {total} test images classified correctly!")
    print(f"✅ Use CLASS_NAMES = {best_order}")
else:
    print(f"\n⚠️  Best accuracy is {best_accuracy:.1f}% with {best_order}")
    print(f"   This suggests test images may not match training distribution")
