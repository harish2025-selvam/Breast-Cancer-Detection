import os
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

# Load model
MODEL_PATH = "breast_cancer_model.h5"
model = load_model(MODEL_PATH)
print("Model loaded successfully.\n")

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
        misclassified.append({
            'filename': img_name,
            'predicted': predicted_class,
            'confidence': confidence,
            'all_scores': {CLASS_NAMES[i]: float(predictions[0][i]) for i in range(3)}
        })
        print(f"❌ {img_name}: {predicted_class.upper()} ({confidence:.2%})")
        print(f"   Scores: benign={predictions[0][0]:.4f}, malignant={predictions[0][1]:.4f}, normal={predictions[0][2]:.4f}")

print("-" * 80)
print(f"\n✅ Correctly classified: {correct}/{len(normal_images)} ({100*correct/len(normal_images):.1f}%)")
print(f"❌ Misclassified: {len(misclassified)}/{len(normal_images)}")

if misclassified:
    print(f"\n🔍 Misclassified as MALIGNANT: {sum(1 for x in misclassified if x['predicted'] == 'malignant')}")
    print(f"🔍 Misclassified as BENIGN: {sum(1 for x in misclassified if x['predicted'] == 'benign')}")
    
    print("\n📋 Misclassified images:")
    for item in misclassified:
        print(f"  - {item['filename']}: {item['predicted'].upper()} ({item['confidence']:.2%})")
