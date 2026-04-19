"""
Test the model using flow_from_directory (same as notebook training)
This will show us the EXACT class order the model was trained with
"""

import os
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# Configuration
MODEL_PATH = 'breast_cancer_model.h5'
MAMMO_DATASET_DIR = r'mammo dataset'
IMAGE_SIZE = (160, 160)
BATCH_SIZE = 16

# Load model
print("Loading model...")
model = load_model(MODEL_PATH)
print("✓ Model loaded\n")

# Create ImageDataGenerator (EXACTLY like the notebook does it)
print("="*100)
print("CREATING DATA GENERATOR WITH MAMMO DATASET (Like Notebook Training)")
print("="*100)
print()

datagen = ImageDataGenerator(rescale=1./255)

try:
    # Use flow_from_directory to read the mammo dataset
    # This will AUTOMATICALLY determine the class order alphabetically
    data_generator = datagen.flow_from_directory(
        MAMMO_DATASET_DIR,
        target_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        shuffle=False
    )
    
    print(f"✓ Data Generator created")
    print(f"  Found {data_generator.num_classes} classes")
    print(f"  Class indices mapping: {data_generator.class_indices}")
    
    # Get the actual class order
    class_names = list(data_generator.class_indices.keys())
    print(f"\n  CLASS_NAMES (in alphabetical order): {class_names}")
    print()
    
    # Create reverse mapping
    idx_to_class = {v: k for k, v in data_generator.class_indices.items()}
    print(f"  Index to class mapping:")
    for idx, class_name in sorted(idx_to_class.items()):
        print(f"    Index {idx} → {class_name}")
    
    print("\n" + "="*100)
    print("TESTING MODEL ON MAMMO DATASET")
    print("="*100)
    print()
    
    # Get first batch and test
    batch_images, batch_labels = next(data_generator)
    
    # Make predictions
    predictions = model.predict(batch_images, verbose=0)
    
    print(f"Testing first {len(batch_images)} images:\n")
    
    correct = 0
    for idx, (img, true_label) in enumerate(zip(batch_images, batch_labels)):
        # Get prediction
        pred = model.predict(np.expand_dims(img, axis=0), verbose=0)[0]
        pred_idx = np.argmax(pred)
        pred_class = class_names[pred_idx]
        confidence = pred[pred_idx]
        
        # Get true label
        true_idx = np.argmax(true_label)
        true_class = class_names[true_idx]
        
        is_correct = (pred_class == true_class)
        correct += int(is_correct)
        
        status = "✓" if is_correct else "✗"
        print(f"  Image {idx+1}: True={true_class:10} Pred={pred_class:10} ({confidence:.4f}) {status}")
    
    accuracy = (correct / len(batch_images)) * 100
    print(f"\nAccuracy on this batch: {accuracy:.1f}%")
    
    print("\n" + "="*100)
    print("CORRECT CLASS_NAMES FOR app.py")
    print("="*100)
    print(f"\nCLASS_NAMES = {class_names}")
    print("\nCopy this into app.py line 39!")
    
except Exception as e:
    print(f"ERROR: {e}")
    print("\nPossible issues:")
    print("1. Mammo dataset folder path is incorrect")
    print("2. Folder structure is malformed")
    print(f"3. Current working directory: {os.getcwd()}")
    print(f"4. Mammo dataset exists: {os.path.exists(MAMMO_DATASET_DIR)}")
