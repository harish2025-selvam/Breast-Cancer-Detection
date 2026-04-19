"""
IMPROVED RETRAINING SCRIPT FOR BREAST CANCER DETECTION
================================================================================
Improvements over previous version:
1. More epochs for better convergence (50 total)
2. Stronger data augmentation for robustness
3. EarlyStopping to prevent overfitting
4. Lower learning rates for stability
5. Batch normalization tuning
6. Learning rate scheduling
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

print("="*80)
print("IMPROVED DATASET MERGE & RETRAIN WITH BETTER HYPERPARAMETERS")
print("="*80)

# ============================================================================
# STEP 1: MERGE DATASETS
# ============================================================================
print("\nSTEP 1: Merging mammo dataset + BUSI dataset")
print("-"*80)

# Define paths
MAMMO_PATH = "mammo dataset"
BUSI_PATH = "archive (11) (1)/Dataset_BUSI_with_GT"
MERGED_DIR = "merged_dataset_improved"
IMAGE_SIZE = (160, 160)

# Clear old merged directory if exists
if os.path.exists(MERGED_DIR):
    shutil.rmtree(MERGED_DIR)

# Create class directories
CLASS_NAMES = ['benign', 'malignant', 'normal']
for class_name in CLASS_NAMES:
    os.makedirs(os.path.join(MERGED_DIR, class_name), exist_ok=True)

print("✓ Created merged_dataset_improved directory\n")

# Counter for unique filenames
merged_counts = {'benign': 0, 'malignant': 0, 'normal': 0}

def process_image(src_path, class_name, target_dir):
    """Process and save image with error handling"""
    if '_mask' in os.path.basename(src_path).lower():
        return False
    
    if not src_path.lower().endswith(('.jpg', '.jpeg', '.png')):
        return False
    
    try:
        with Image.open(src_path) as img:
            img = img.convert('RGB')
            img = img.resize(IMAGE_SIZE)
            
            filename = f"{class_name}_{merged_counts[class_name]:05d}.jpg"
            target_path = os.path.join(target_dir, class_name, filename)
            img.save(target_path, "JPEG", quality=95)
            
            merged_counts[class_name] += 1
            return True
    except Exception as e:
        return False

# Process MAMMO dataset
print("Processing MAMMO DATASET:")
print("-"*80)
mammo_counts = {'benign': 0, 'malignant': 0, 'normal': 0}
for class_name in CLASS_NAMES:
    class_path = os.path.join(MAMMO_PATH, class_name)
    if os.path.exists(class_path):
        files = [f for f in os.listdir(class_path) if os.path.isfile(os.path.join(class_path, f))]
        for file in files:
            if process_image(os.path.join(class_path, file), class_name, MERGED_DIR):
                mammo_counts[class_name] += 1
        print(f"  {class_name.upper()}: {mammo_counts[class_name]} images")

# Process BUSI dataset
print("\nProcessing BUSI DATASET:")
print("-"*80)
busi_counts = {'benign': 0, 'malignant': 0, 'normal': 0}
for class_name in CLASS_NAMES:
    class_path = os.path.join(BUSI_PATH, class_name)
    if os.path.exists(class_path):
        files = [f for f in os.listdir(class_path) if os.path.isfile(os.path.join(class_path, f))]
        for file in files:
            if process_image(os.path.join(class_path, file), class_name, MERGED_DIR):
                busi_counts[class_name] += 1
        print(f"  {class_name.upper()}: {busi_counts[class_name]} images")

print("\nMERGED DATASET SUMMARY:")
print("-"*80)
total_images = 0
for class_name in CLASS_NAMES:
    count = merged_counts[class_name]
    mammo = mammo_counts[class_name]
    busi = busi_counts[class_name]
    print(f"  {class_name.upper()}: {count} total (MAMMO: {mammo}, BUSI: {busi})")
    total_images += count
print(f"  TOTAL: {total_images} images\n")

# ============================================================================
# STEP 2: SPLIT DATASET (Train/Val/Test)
# ============================================================================
print("STEP 2: Splitting into train/val/test (70/15/15)")
print("-"*80)

TRAIN_DIR = "train_improved"
VAL_DIR = "val_improved"
TEST_DIR = "test_improved"

for split_dir in [TRAIN_DIR, VAL_DIR, TEST_DIR]:
    if os.path.exists(split_dir):
        shutil.rmtree(split_dir)
    for class_name in CLASS_NAMES:
        os.makedirs(os.path.join(split_dir, class_name), exist_ok=True)

split_summary = {'train': {}, 'val': {}, 'test': {}}

for class_name in CLASS_NAMES:
    class_path = os.path.join(MERGED_DIR, class_name)
    all_images = [f for f in os.listdir(class_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    random.shuffle(all_images)
    
    num_images = len(all_images)
    num_train = int(num_images * 0.70)
    num_val = int(num_images * 0.15)
    num_test = num_images - num_train - num_val
    
    # Split
    train_images = all_images[:num_train]
    val_images = all_images[num_train:num_train + num_val]
    test_images = all_images[num_train + num_val:]
    
    # Copy to split directories
    for img in train_images:
        shutil.copy(os.path.join(class_path, img), os.path.join(TRAIN_DIR, class_name, img))
    for img in val_images:
        shutil.copy(os.path.join(class_path, img), os.path.join(VAL_DIR, class_name, img))
    for img in test_images:
        shutil.copy(os.path.join(class_path, img), os.path.join(TEST_DIR, class_name, img))
    
    split_summary['train'][class_name] = num_train
    split_summary['val'][class_name] = num_val
    split_summary['test'][class_name] = num_test
    
    print(f"  {class_name.upper()}: Train={num_train}, Val={num_val}, Test={num_test}")

total_train = sum(split_summary['train'].values())
total_val = sum(split_summary['val'].values())
total_test = sum(split_summary['test'].values())
print(f"  TOTAL: Train={total_train}, Val={total_val}, Test={total_test}\n")

# ============================================================================
# STEP 3: CREATE DATA GENERATORS WITH STRONG AUGMENTATION
# ============================================================================
print("STEP 3: Creating data generators with strong augmentation")
print("-"*80)

BATCH_SIZE = 16

# IMPROVED AUGMENTATION: More aggressive for better generalization
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=40,           # Increased from 30
    width_shift_range=0.2,       # Added
    height_shift_range=0.2,      # Added
    zoom_range=0.3,
    horizontal_flip=True,
    vertical_flip=True,          # Added
    brightness_range=[0.6, 1.4], # More extreme
    shear_range=0.15,            # Added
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
# STEP 4: BUILD MODEL WITH IMPROVED ARCHITECTURE
# ============================================================================
print("STEP 4: Building improved MobileNetV2 model")
print("-"*80)

base_model = MobileNetV2(
    input_shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3),
    include_top=False,
    weights='imagenet'
)
base_model.trainable = False

# Build head with more layers for better feature extraction
x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(256, activation='relu')(x)  # Increased from 128
x = Dropout(0.4)(x)                   # More aggressive dropout
x = Dense(128, activation='relu')(x)  # Added extra layer
x = Dropout(0.3)(x)
predictions = Dense(train_generator.num_classes, activation='softmax')(x)

model = Model(inputs=base_model.input, outputs=predictions)

# IMPROVED OPTIMIZER: Lower learning rate
model.compile(
    optimizer=Adam(learning_rate=5e-5),  # Reduced from 1e-4
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

print("✓ Model built with improved architecture\n")

# ============================================================================
# STEP 5: TRAIN WITH IMPROVEMENTS
# ============================================================================
print("STEP 5: Training with EarlyStopping and LR scheduling")
print("-"*80)

# Callbacks for better training
early_stop = EarlyStopping(
    monitor='val_loss',
    patience=8,              # Stop if no improvement for 8 epochs
    restore_best_weights=True,
    verbose=1
)

reduce_lr = ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.5,              # Reduce LR by 50%
    patience=4,
    min_lr=1e-7,
    verbose=1
)

print("Training Phase 1: Base frozen (30 epochs)")
print("-"*40)

history1 = model.fit(
    train_generator,
    epochs=30,
    validation_data=validation_generator,
    callbacks=[early_stop, reduce_lr],
    verbose=1
)

print("\n✓ Phase 1 training complete!\n")

# ============================================================================
# STEP 6: FINE-TUNE
# ============================================================================
print("STEP 6: Fine-tuning with unfrozen layers")
print("-"*80)

base_model.trainable = True

# Freeze all except last 30 layers (more aggressive unfreezing)
for layer in base_model.layers[:-30]:
    layer.trainable = False

model.compile(
    optimizer=Adam(learning_rate=1e-5),  # Even lower
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

print("Training Phase 2: Fine-tuning (20 epochs)")
print("-"*40)

history2 = model.fit(
    train_generator,
    epochs=20,
    validation_data=validation_generator,
    callbacks=[early_stop, reduce_lr],
    verbose=1
)

print("\n✓ Fine-tuning complete!\n")

# ============================================================================
# STEP 7: EVALUATE
# ============================================================================
print("STEP 7: Evaluating model on test set")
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

# Prediction distribution
print("\nPrediction Distribution:")
for i, class_name in enumerate(class_names_list):
    pred_count = np.sum(predicted_classes == i)
    actual_count = np.sum(test_labels == i)
    print(f"  {class_name}: {pred_count} predictions, {actual_count} actual")

# ============================================================================
# STEP 8: SAVE MODEL
# ============================================================================
print("\nSTEP 8: Saving improved model")
print("-"*80)

model_path = "breast_cancer_model_improved.h5"
model.save(model_path)
print(f"✓ Model saved: {model_path}\n")

# ============================================================================
# FINAL SUMMARY
# ============================================================================
print("="*80)
print("IMPROVED RETRAINING COMPLETE!")
print("="*80)
print(f"\n✓ Merged Datasets: {total_images} images")
print(f"✓ Training Images: {total_train}")
print(f"✓ Test Accuracy: {test_accuracy*100:.2f}%")
print(f"✓ Model saved: {model_path}")
print(f"\nCLASS_NAMES = {class_names_list}")
print("\nNEXT STEPS:")
print("1. copy breast_cancer_model_improved.h5 breast_cancer_model.h5")
print("2. Restart Flask server")
print("3. Test frontend predictions\n")
