"""Test the medical validator model with real images"""
import tensorflow as tf
import numpy as np
from PIL import Image
import os

# Load the validator model
validator_model = tf.keras.models.load_model('medical_validator_checkpoint.h5')

# Test with a few images to see validation scores
test_images = []

# Get some medical images (should score high, > 0.5)
medical_dir = 'local_train/benign'
if os.path.exists(medical_dir):
    for f in os.listdir(medical_dir)[:2]:
        if f.endswith(('.jpg', '.png', '.jpeg')):
            test_images.append((os.path.join(medical_dir, f), 'Medical'))

# Get some non-medical images (should score low, < 0.5) - using validation set
nonmedical_dir = 'local_val'
if os.path.exists(nonmedical_dir):
    for f in os.listdir(nonmedical_dir)[:2]:
        if f.endswith(('.jpg', '.png', '.jpeg')):
            test_images.append((os.path.join(nonmedical_dir, f), 'Non-Medical'))

print('Testing Medical Validator:')
print('=' * 60)

for img_path, label in test_images:
    try:
        img = Image.open(img_path).convert('RGB')
        img = img.resize((160, 160))
        img_array = np.array(img) / 255.0
        img_array = np.expand_dims(img_array, axis=0)
        
        pred = validator_model.predict(img_array, verbose=0)[0][0]
        is_medical = pred > 0.5
        
        print(f'Path: {img_path}')
        print(f'Expected: {label}')
        print(f'Validation Score: {pred:.4f}')
        result_text = 'Medical' if is_medical else 'Non-Medical'
        print(f'Result: {result_text}')
        match = (label == 'Medical' and is_medical) or (label == 'Non-Medical' and not is_medical)
        match_text = '✓' if match else '✗'
        print(f'Match: {match_text}')
        print('-' * 60)
    except Exception as e:
        print(f'Error processing {img_path}: {e}')
        print('-' * 60)

print("\n⚠️ IMPORTANT: If all scores are > 0.5 or all < 0.5, the validator may not be discriminating properly.")
print("This would explain why non-medical images are not being rejected.")
