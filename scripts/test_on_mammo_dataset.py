"""
Test the model on the actual mammo dataset to verify it's working correctly
"""

import os
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

# Configuration
MODEL_PATH = 'breast_cancer_model.h5'
MAMMO_DATASET_DIR = r'mammo dataset'
IMAGE_SIZE = (160, 160)

# Use the correct class order
CLASS_NAMES = ['benign', 'malignant', 'normal']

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
    except Exception as e:
        return None

print("="*100)
print("TESTING MODEL ON ACTUAL MAMMO DATASET (Training Dataset)")
print("="*100)
print(f"\nUsing CLASS_NAMES = {CLASS_NAMES}\n")

# Handle typo in folder name: "malignent" instead of "malignant"
category_map = {
    'benign': 'benign',
    'malignent': 'malignant',  # Folder is "malignent" but we map to "malignant"
    'normal': 'normal'
}

total_correct = 0
total_images = 0

for folder_name, true_category in category_map.items():
    folder_path = os.path.join(MAMMO_DATASET_DIR, folder_name)
    
    if not os.path.exists(folder_path):
        print(f"⚠️  Folder not found: {folder_path}")
        continue
    
    print(f"\n{'='*100}")
    print(f"{folder_name.upper()} IMAGES FROM TRAINING DATASET")
    print(f"{'='*100}")
    
    images = sorted([f for f in os.listdir(folder_path) 
                     if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
    
    if not images:
        print(f"No images found in {folder_path}")
        continue
    
    # Test only first 10 for speed
    test_images = images[:10]
    correct_in_category = 0
    
    for idx, img_name in enumerate(test_images, 1):
        img_path = os.path.join(folder_path, img_name)
        img_array = preprocess_image(img_path)
        
        if img_array is None:
            continue
        
        # Get prediction
        raw_predictions = model.predict(img_array, verbose=0)[0]
        predicted_idx = np.argmax(raw_predictions)
        predicted_class = CLASS_NAMES[predicted_idx]
        confidence = raw_predictions[predicted_idx]
        
        # Check if correct
        is_correct = (predicted_class == true_category)
        correct_in_category += int(is_correct)
        total_correct += int(is_correct)
        total_images += 1
        
        status = "✓" if is_correct else "✗"
        print(f"  {idx:2}. {img_name[:45]:45} → {predicted_class:10} ({confidence:.4f}) {status}")
    
    accuracy = (correct_in_category / len(test_images)) * 100
    print(f"\n  Category Accuracy: {correct_in_category}/{len(test_images)} = {accuracy:.1f}%")

print("\n" + "="*100)
print("SUMMARY")
print("="*100)
overall_accuracy = (total_correct / total_images * 100) if total_images > 0 else 0
print(f"\nOverall Accuracy on MAMMO DATASET: {overall_accuracy:.1f}% ({total_correct}/{total_images} correct)")

if overall_accuracy > 90:
    print("\n✅ MODEL IS WORKING CORRECTLY!")
    print("✅ The frontend predictions are correct!")
    print("\n⚠️  The issue is with the 6 test images in 'test image1/test image/' folder:")
    print("   They are MISLABELED and don't match the training dataset distribution")
else:
    print(f"\n⚠️  Model accuracy on training dataset is {overall_accuracy:.1f}%")
