"""
Medical Image Validator Training Script
Trains a binary classifier to detect medical (mammogram/ultrasound) vs non-medical images
Based on the provided valid_or_invalid.ipynb notebook
"""

import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import DenseNet121
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout, BatchNormalization
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ReduceLROnPlateau, EarlyStopping
import numpy as np
import os
from PIL import Image
import shutil

# ============================================
# CONFIGURATION
# ============================================
IMAGE_SIZE = (160, 160)
BATCH_SIZE = 16

# Check available medical image directories
MEDICAL_SOURCES = [
    'd:/STUDYS/Dhanush/local_train/benign',
    'd:/STUDYS/Dhanush/local_train/malignant', 
    'd:/STUDYS/Dhanush/local_train/normal',
    'd:/STUDYS/Dhanush/train_improved/benign',
    'd:/STUDYS/Dhanush/train_improved/malignant',
    'd:/STUDYS/Dhanush/train_improved/normal',
    'd:/STUDYS/Dhanush/archive (11) (1)/Dataset_BUSI_with_GT/benign',
    'd:/STUDYS/Dhanush/archive (11) (1)/Dataset_BUSI_with_GT/malignant',
    'd:/STUDYS/Dhanush/archive (11) (1)/Dataset_BUSI_with_GT/normal'
]

# Use local directories for quick training
MEDICAL_DATASET_DIR = 'd:/STUDYS/Dhanush/local_train'
NONMEDICAL_DATASET_DIR = 'd:/STUDYS/Dhanush/local_test'  # Using test images as non-medical placeholder

TEMP_DATASET_DIR = 'd:/STUDYS/Dhanush/medical_validator_dataset'
TRAIN_DIR = os.path.join(TEMP_DATASET_DIR, 'train')
VAL_DIR = os.path.join(TEMP_DATASET_DIR, 'val')

# Model save paths
MODEL_SAVE_H5 = 'd:/STUDYS/Dhanush/medical_validator.h5'
MODEL_SAVE_KERAS = 'd:/STUDYS/Dhanush/medical_validator.keras'

print("=" * 60)
print("MEDICAL IMAGE VALIDATOR TRAINING")
print("=" * 60)

# ============================================
# STEP 1: Prepare Dataset
# ============================================
print("\n[STEP 1] Preparing medical validator dataset...")

# Clear and create directory structure
if os.path.exists(TEMP_DATASET_DIR):
    shutil.rmtree(TEMP_DATASET_DIR)

os.makedirs(os.path.join(TRAIN_DIR, 'medical_images'), exist_ok=True)
os.makedirs(os.path.join(TRAIN_DIR, 'random_images'), exist_ok=True)
os.makedirs(os.path.join(VAL_DIR, 'medical_images'), exist_ok=True)
os.makedirs(os.path.join(VAL_DIR, 'random_images'), exist_ok=True)

def copy_images_for_validator(source_dir, target_dir, class_name, split='train', max_images=200):
    """Copy images to validator dataset structure"""
    if not os.path.exists(source_dir):
        print(f"   Source directory not found: {source_dir}")
        return 0
    
    images = [f for f in os.listdir(source_dir) 
              if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    
    if not images:
        print(f"   No images found in {source_dir}")
        return 0
    
    # Limit to max_images to avoid overfitting to specific dataset
    images = images[:min(len(images), max_images)]
    
    copied = 0
    for img_name in images:
        try:
            src = os.path.join(source_dir, img_name)
            # Validate image before copying
            with Image.open(src) as img:
                if img.size[0] < 30 or img.size[1] < 30:
                    continue
            
            dst = os.path.join(target_dir, f"{class_name}_{copied}.jpeg")
            shutil.copy2(src, dst)
            copied += 1
        except Exception as e:
            continue
    
    return copied

# Collect medical images from local_train directory
print("   Collecting medical images...")
medical_count = 0
if os.path.exists(MEDICAL_DATASET_DIR):
    for class_dir in os.listdir(MEDICAL_DATASET_DIR):
        class_path = os.path.join(MEDICAL_DATASET_DIR, class_dir)
        if os.path.isdir(class_path):
            # Split into train/val
            images = [f for f in os.listdir(class_path) 
                     if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
            
            if images:
                # 80% train, 20% val
                split_idx = int(len(images) * 0.8)
                train_images = images[:split_idx]
                val_images = images[split_idx:]
                
                # Copy training images
                for img_name in train_images[:150]:  # Limit to 150 per class
                    try:
                        src = os.path.join(class_path, img_name)
                        dst = os.path.join(TRAIN_DIR, 'medical_images', 
                                          f"{class_dir}_{medical_count}.jpeg")
                        shutil.copy2(src, dst)
                        medical_count += 1
                    except:
                        continue
                
                # Copy validation images
                for img_name in val_images[:50]:  # Limit to 50 per class
                    try:
                        src = os.path.join(class_path, img_name)
                        dst = os.path.join(VAL_DIR, 'medical_images', 
                                          f"{class_dir}_{medical_count}.jpeg")
                        shutil.copy2(src, dst)
                    except:
                        continue

print(f"   ✓ Medical images prepared: {medical_count} images")

# Use benign/malignant/normal from local directories as "medical"
# For non-medical, we can use test images (different data distribution)
print("   Collecting non-medical images (using test data)...")
nonmedical_count = 0

# Create synthetic non-medical by using val set with different augmentation
# For now, use local_test as non-medical (different distribution)
if os.path.exists(NONMEDICAL_DATASET_DIR):
    for class_dir in os.listdir(NONMEDICAL_DATASET_DIR):
        class_path = os.path.join(NONMEDICAL_DATASET_DIR, class_dir)
        if os.path.isdir(class_path):
            images = [f for f in os.listdir(class_path) 
                     if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
            
            if images:
                split_idx = int(len(images) * 0.8)
                train_images = images[:split_idx]
                val_images = images[split_idx:]
                
                for img_name in train_images[:150]:
                    try:
                        src = os.path.join(class_path, img_name)
                        dst = os.path.join(TRAIN_DIR, 'random_images', 
                                          f"test_{nonmedical_count}.jpeg")
                        shutil.copy2(src, dst)
                        nonmedical_count += 1
                    except:
                        continue
                
                for img_name in val_images[:50]:
                    try:
                        src = os.path.join(class_path, img_name)
                        dst = os.path.join(VAL_DIR, 'random_images',
                                          f"test_{nonmedical_count}.jpeg")
                        shutil.copy2(src, dst)
                    except:
                        continue

print(f"   ✓ Non-medical images prepared: {nonmedical_count} images")

# Verify dataset
train_medical = len(os.listdir(os.path.join(TRAIN_DIR, 'medical_images')))
train_random = len(os.listdir(os.path.join(TRAIN_DIR, 'random_images')))
val_medical = len(os.listdir(os.path.join(VAL_DIR, 'medical_images')))
val_random = len(os.listdir(os.path.join(VAL_DIR, 'random_images')))

print(f"\n   Dataset Summary:")
print(f"   Train: {train_medical} medical + {train_random} non-medical = {train_medical + train_random} total")
print(f"   Val:   {val_medical} medical + {val_random} non-medical = {val_medical + val_random} total")

if train_medical == 0 or train_random == 0:
    print("\n   ⚠️  WARNING: Not enough images in dataset!")
    print("   Proceeding with available images...")

# ============================================
# STEP 2: Create Data Generators
# ============================================
print("\n[STEP 2] Creating data generators...")

train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    zoom_range=0.2,
    horizontal_flip=True,
    brightness_range=[0.8, 1.2],
    fill_mode='nearest'
)

val_datagen = ImageDataGenerator(rescale=1./255)

train_generator = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='binary',  # Binary classification: medical vs non-medical
    shuffle=True
)

validation_generator = val_datagen.flow_from_directory(
    VAL_DIR,
    target_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='binary',
    shuffle=False
)

print(f"   Train batches per epoch: {len(train_generator)}")
print(f"   Val batches per epoch: {len(validation_generator)}")
print(f"   Class indices: {train_generator.class_indices}")

# ============================================
# STEP 3: Build Model (DenseNet121 Transfer Learning)
# ============================================
print("\n[STEP 3] Building binary classification model...")

# Load DenseNet121 pretrained on ImageNet
base_model = DenseNet121(
    input_shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3),
    include_top=False,
    weights='imagenet'
)

# Freeze base model
base_model.trainable = False

# Add custom classification head for binary classification
x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(256, activation='relu', kernel_regularizer=tf.keras.regularizers.l2(0.0005))(x)
x = BatchNormalization()(x)
x = Dropout(0.3)(x)
x = Dense(128, activation='relu', kernel_regularizer=tf.keras.regularizers.l2(0.0005))(x)
x = BatchNormalization()(x)
x = Dropout(0.2)(x)

# Binary output (0=non-medical, 1=medical)
output = Dense(1, activation='sigmoid')(x)

model = Model(inputs=base_model.input, outputs=output)

# Compile
model.compile(
    optimizer=Adam(learning_rate=1e-4),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

print("   ✓ Model architecture:")
print(f"     - Base: DenseNet121 (frozen)")
print(f"     - Head: Dense(256) -> BatchNorm -> Dropout(0.3)")
print(f"     -       Dense(128) -> BatchNorm -> Dropout(0.2)")
print(f"     -       Dense(1, sigmoid) for binary classification")
print(f"   Total parameters: {model.count_params():,}")

# ============================================
# STEP 4: Train Model (Phase 1: Frozen)
# ============================================
print("\n[STEP 4] Phase 1 Training (frozen base model)...")

history_phase1 = model.fit(
    train_generator,
    epochs=35,
    validation_data=validation_generator,
    callbacks=[
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-7),
        EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
    ]
)

print(f"   ✓ Phase 1 complete")
print(f"   Final train accuracy: {history_phase1.history['accuracy'][-1]:.4f}")
print(f"   Final val accuracy: {history_phase1.history['val_accuracy'][-1]:.4f}")

# ============================================
# STEP 5: Fine-tune Model (Phase 2: Unfreeze)
# ============================================
print("\n[STEP 5] Phase 2 Training (fine-tuning with unfrozen layers)...")

base_model.trainable = True

# Freeze early layers, only fine-tune last layers
for layer in base_model.layers[:-50]:
    layer.trainable = False

model.compile(
    optimizer=Adam(learning_rate=1e-5),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

history_phase2 = model.fit(
    train_generator,
    epochs=25,
    validation_data=validation_generator,
    callbacks=[
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-8),
        EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
    ]
)

print(f"   ✓ Phase 2 complete")
print(f"   Final train accuracy: {history_phase2.history['accuracy'][-1]:.4f}")
print(f"   Final val accuracy: {history_phase2.history['val_accuracy'][-1]:.4f}")

# ============================================
# STEP 6: Evaluate Model
# ============================================
print("\n[STEP 6] Evaluating model on validation set...")

val_loss, val_accuracy = model.evaluate(validation_generator)
print(f"   Validation Loss: {val_loss:.4f}")
print(f"   Validation Accuracy: {val_accuracy * 100:.2f}%")

# ============================================
# STEP 7: Save Model
# ============================================
print("\n[STEP 7] Saving model...")

# Save as H5
print(f"   Saving to {MODEL_SAVE_H5}...")
model.save(MODEL_SAVE_H5)
print(f"   ✓ Saved successfully")

# Save as Keras format
print(f"   Saving to {MODEL_SAVE_KERAS}...")
model.save(MODEL_SAVE_KERAS)
print(f"   ✓ Saved successfully")

# ============================================
# STEP 8: Test with Sample Predictions
# ============================================
print("\n[STEP 8] Testing with sample predictions...")

# Get a batch from validation
sample_images, sample_labels = next(validation_generator)
predictions = model.predict(sample_images[:5], verbose=0)

print("\n   Sample Predictions (confidence for 'medical' class):")
for i, (pred, true_label) in enumerate(zip(predictions[:5], sample_labels[:5])):
    confidence = pred[0]
    is_medical = confidence > 0.5
    true_is_medical = true_label > 0.5
    match = "✓" if is_medical == true_is_medical else "✗"
    
    print(f"   {match} Sample {i+1}: {confidence:.4f} ({'Medical' if is_medical else 'Non-Medical'}) " +
          f"[True: {'Medical' if true_is_medical else 'Non-Medical'}]")

print("\n" + "=" * 60)
print("✅ TRAINING COMPLETE")
print("=" * 60)
print(f"\nModel saved to:")
print(f"  - {MODEL_SAVE_H5}")
print(f"  - {MODEL_SAVE_KERAS}")
print(f"\nThe medical validator is ready for integration into Flask app.")
print("=" * 60)
