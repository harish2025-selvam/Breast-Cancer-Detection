from tensorflow.keras.models import load_model
import numpy as np
from tensorflow.keras.preprocessing import image
import os

print('Loading model: breast_cancer_model_optimized.h5')
model = load_model('breast_cancer_model_optimized.h5')
IMAGE_SIZE = (160, 160)
CLASS_NAMES = ['benign', 'malignant', 'normal']
TEST_DIR = 'test_improved/normal'

print(f'Loading normal test images from: {TEST_DIR}')
normal_images = sorted([f for f in os.listdir(TEST_DIR) if f.endswith('.jpg')])
print(f'Found {len(normal_images)} images')

correct = 0
mal_count = 0
ben_count = 0
misclassified = []

print('Evaluating images...')
for i, img_name in enumerate(normal_images):
    img_path = os.path.join(TEST_DIR, img_name)
    img = image.load_img(img_path, target_size=IMAGE_SIZE)
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array /= 255.0
    predictions = model.predict(img_array, verbose=0)
    predicted_class_idx = np.argmax(predictions[0])
    predicted_class = CLASS_NAMES[predicted_class_idx]
    is_correct = (predicted_class == 'normal')
    
    if is_correct:
        correct += 1
    else:
        if predicted_class == 'malignant':
            mal_count += 1
        elif predicted_class == 'benign':
            ben_count += 1
        misclassified.append((img_name, predicted_class, predictions[0][predicted_class_idx]))
    
    if (i + 1) % 100 == 0:
        print(f'  Processed {i + 1}/{len(normal_images)} images')

print()
print('='*60)
print('NORMAL CLASS ANALYSIS RESULTS')
print('='*60)
print(f'Total normal images: {len(normal_images)}')
print(f'Correctly classified: {correct}/{len(normal_images)} ({100*correct/len(normal_images):.1f}%)')
print(f'Misclassified: {len(misclassified)}')
print(f'  - As MALIGNANT: {mal_count}')
print(f'  - As BENIGN: {ben_count}')
print()
print('Top 10 misclassifications: ')
for x in sorted(misclassified, key=lambda x: x[2], reverse=True)[:10]:
    print(f'  {x[0]}: {x[1].upper()} ({x[2]:.2%})')
print('='*60)
