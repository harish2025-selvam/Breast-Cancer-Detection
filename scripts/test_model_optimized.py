import os
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

# Load model
MODEL_PATH = "breast_cancer_model_optimized.h5"
model = load_model(MODEL_PATH)
print(f"Model loaded successfully: {MODEL_PATH}\n")

# Define image size and classes
IMAGE_SIZE = (160, 160)
CLASS_NAMES = ['benign', 'malignant', 'normal']

# Test directory
TEST_DIR = "test_improved/normal"

# Get all normal test images
normal_images = sorted([f for f in os.listdir(TEST_DIR) if f.endswith('.jpg')])
print(f"Total normal images to test: {len(normal_images)}\n")

# Track results
correct = 0
misclassified_as_malignant = 0
misclassified_as_benign = 0
misclassified = []

print("Testing normal images...")
print("-" * 80)

for img_name in normal_images:
    img_path = os.path.join(TEST_DIR, img_name)
    
    # Load and preprocess image
    img = image.load_img(img_path, target_size=IMAGE_SIZE)
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array /= 255.0
    
    # Predict
    predictions = model.predict(img_array, verbose=0)
    predicted_class_idx = np.argmax(predictions[0])
    predicted_class = CLASS_NAMES[predicted_class_idx]
    confidence = predictions[0][predicted_class_idx]
    
    # Check if correct
    is_correct = (predicted_class == 'normal')
    
    if is_correct:
        correct += 1
    else:
        if predicted_class == 'malignant':
            misclassified_as_malignant += 1
        else:
            misclassified_as_benign += 1
            
        misclassified.append({
            'filename': img_name,
            'predicted': predicted_class,
            'confidence': confidence,
            'all_scores': {CLASS_NAMES[i]: float(predictions[0][i]) for i in range(3)}
        })

# Print results summary
print("\n" + "=" * 80)
print("RESULTS SUMMARY")
print("=" * 80)
print(f"Total normal images: {len(normal_images)}")
print(f"Correctly classified as NORMAL: {correct}/{len(normal_images)} ({100*correct/len(normal_images):.1f}%)")
print(f"\nMisclassified images: {len(misclassified)}/{len(normal_images)} ({100*len(misclassified)/len(normal_images):.1f}%)")
print(f"  - Misclassified as MALIGNANT: {misclassified_as_malignant}")
print(f"  - Misclassified as BENIGN: {misclassified_as_benign}")

if misclassified:
    print("\n" + "-" * 80)
    print("TOP MISCLASSIFIED IMAGES (sorted by confidence):")
    print("-" * 80)
    sorted_misclassified = sorted(misclassified, key=lambda x: x['confidence'], reverse=True)
    for i, item in enumerate(sorted_misclassified[:10], 1):
        print(f"{i}. {item['filename']}")
        print(f"   Predicted: {item['predicted'].upper()} (confidence: {item['confidence']:.2%})")
        print(f"   All scores - Benign: {item['all_scores']['benign']:.4f}, Malignant: {item['all_scores']['malignant']:.4f}, Normal: {item['all_scores']['normal']:.4f}")
        print()
