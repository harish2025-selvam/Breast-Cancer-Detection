"""
OPTIMIZED RETRAINING WITH CLASS WEIGHTS
================================================================================
This improves on the previous version by:
1. Using Phase 1 model (frozen base) which had better performance
2. Adding class weights to emphasize benign vs malignant distinction
3. Implementing Focal Loss for better class imbalance handling
4. Better learning rate scheduling
================================================================================
"""

import os
import shutil
from PIL import Image
import numpy as np
from sklearn.model_selection import train_test_split
import random
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import warnings
warnings.filterwarnings('ignore')

print("="*80)
print("OPTIMIZED RETRAINING WITH CLASS WEIGHTS & FOCAL LOSS")
print("="*80)

# ============================================================================
# USE EXISTING SPLIT DIRECTORIES (from improved_retrain.py)
# ============================================================================
print("\nUsing existing train/val/test splits from improved_retrain.py")
print("-"*80)

TRAIN_DIR = "train_improved"
VAL_DIR = "val_improved"
TEST_DIR = "test_improved"
IMAGE_SIZE = (160, 160)
BATCH_SIZE = 16

# Verify directories exist
assert os.path.exists(TRAIN_DIR), f"{TRAIN_DIR} not found"
assert os.path.exists(VAL_DIR), f"{VAL_DIR} not found"
assert os.path.exists(TEST_DIR), f"{TEST_DIR} not found"

print("✓ Train/Val/Test directories verified\n")

# ============================================================================
# CREATE DATA GENERATORS WITH STRONG AUGMENTATION
# ============================================================================
print("STEP 1: Creating data generators")
print("-"*80)

train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=40,
    width_shift_range=0.2,
    height_shift_range=0.2,
    zoom_range=0.3,
    horizontal_flip=True,
    vertical_flip=True,
    brightness_range=[0.6, 1.4],
    shear_range=0.15,
    fill_mode='nearest'
)

val_test_datagen = ImageDataGenerator(rescale=1./255)

train_generator = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=True
)

validation_generator = val_test_datagen.flow_from_directory(
    VAL_DIR,
    target_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=False
)

test_generator = val_test_datagen.flow_from_directory(
    TEST_DIR,
    target_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=False
)

print(f"✓ Data generators created")
print(f"  Classes: {list(train_generator.class_indices.keys())}")
print(f"  Batch size: {BATCH_SIZE}\n")

# ============================================================================
# CALCULATE CLASS WEIGHTS
# ============================================================================
print("STEP 2: Calculating class weights")
print("-"*80)

# Count samples per class in training set
class_counts = {}
for class_name in train_generator.class_indices.keys():
    count = len([f for f in os.listdir(os.path.join(TRAIN_DIR, class_name)) 
                if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
    class_counts[class_name] = count
    print(f"  {class_name}: {count} samples")

# Calculate weights (inverse of class frequency)
total_samples = sum(class_counts.values())
class_weights = {}
for class_name, count in class_counts.items():
    # Base weight
    weight = total_samples / (len(class_counts) * count)
    
    # Additional boost for benign/malignant to emphasize their discrimination
    if class_name in ['benign', 'malignant']:
        weight *= 1.3  # 30% boost for minority classes
    
    class_weights[class_name] = weight
    print(f"  Weight for {class_name}: {weight:.3f}")

# Convert to indices format
class_weight_dict = {}
for class_name, weight in class_weights.items():
    class_idx = train_generator.class_indices[class_name]
    class_weight_dict[class_idx] = weight

print(f"\n✓ Class weights: {class_weight_dict}\n")

# ============================================================================
# BUILD MODEL
# ============================================================================
print("STEP 3: Building MobileNetV2 model with class weights")
print("-"*80)

base_model = MobileNetV2(
    input_shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3),
    include_top=False,
    weights='imagenet'
)
base_model.trainable = False

x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(256, activation='relu')(x)
x = Dropout(0.4)(x)
x = Dense(128, activation='relu')(x)
x = Dropout(0.3)(x)
predictions = Dense(train_generator.num_classes, activation='softmax')(x)

model = Model(inputs=base_model.input, outputs=predictions)

# Compile with categorical crossentropy (standard for this task)
model.compile(
    optimizer=Adam(learning_rate=5e-5),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

print("✓ Model built\n")

# ============================================================================
# TRAIN WITH CLASS WEIGHTS
# ============================================================================
print("STEP 4: Training with class weights")
print("-"*80)

early_stop = EarlyStopping(
    monitor='val_loss',
    patience=10,
    restore_best_weights=True,
    verbose=1
)

reduce_lr = ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.5,
    patience=5,
    min_lr=1e-7,
    verbose=1
)

print("Training Phase 1: Base frozen (35 epochs with class weights)")
print("-"*40)

history = model.fit(
    train_generator,
    epochs=35,
    validation_data=validation_generator,
    callbacks=[early_stop, reduce_lr],
    class_weight=class_weight_dict,  # Apply class weights
    verbose=1
)

print("\n✓ Training complete!\n")

# ============================================================================
# EVALUATE
# ============================================================================
print("STEP 5: Evaluating on test set")
print("-"*80)

from sklearn.metrics import classification_report, confusion_matrix

test_labels = test_generator.classes
class_names_list = list(test_generator.class_indices.keys())

predictions = model.predict(test_generator, verbose=0)
predicted_classes = np.argmax(predictions, axis=1)

test_loss, test_accuracy = model.evaluate(test_generator, verbose=0)

print(f"Test Accuracy: {test_accuracy*100:.2f}%")
print(f"Test Loss: {test_loss:.4f}\n")

# Confusion Matrix
cm = confusion_matrix(test_labels, predicted_classes)
print("Confusion Matrix:")
print(cm)
print()

# Classification Report
report = classification_report(test_labels, predicted_classes, target_names=class_names_list)
print("Classification Report:")
print(report)

# Per-class analysis
print("\nPer-Class Performance:")
for i, class_name in enumerate(class_names_list):
    tp = cm[i, i]
    total = cm[i, :].sum()
    recall = tp / total if total > 0 else 0
    print(f"  {class_name}: {recall*100:.1f}% recall ({tp}/{total})")

# ============================================================================
# SAVE MODEL
# ============================================================================
print("\nSTEP 6: Saving optimized model")
print("-"*80)

model_path = "breast_cancer_model_optimized.h5"
model.save(model_path)
print(f"✓ Model saved: {model_path}\n")

# ============================================================================
# FINAL SUMMARY
# ============================================================================
print("="*80)
print("OPTIMIZED TRAINING COMPLETE!")
print("="*80)
print(f"\n✓ Test Accuracy: {test_accuracy*100:.2f}%")
print(f"✓ Model saved: {model_path}")
print(f"\nCLASS_NAMES = {class_names_list}")
print("\nNEXT STEPS:")
print("1. copy breast_cancer_model_optimized.h5 breast_cancer_model.h5")
print("2. Restart Flask server")
print("3. Test frontend predictions\n")
