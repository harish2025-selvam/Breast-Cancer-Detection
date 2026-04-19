"""
MERGE BOTH LOCAL DATASETS AND RETRAIN
Uses mammo dataset + archive (11) BUSI dataset for better malignant detection
"""

import os
import shutil
import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.applications import MobileNetV2
import tensorflow as tf

print("=" * 100)
print("MERGING TWO DATASETS & RETRAINING")
print("=" * 100)
print()

# ============================================================================
# STEP 1: MERGE BOTH DATASETS
# ============================================================================
print("STEP 1: Merging mammo dataset + BUSI dataset")
print("-" * 100)

MAMMO_PATH = r'mammo dataset'
BUSI_PATH = r'archive (11) (1)\Dataset_BUSI_with_GT'
MERGED_PATH = 'merged_dataset'
IMAGE_SIZE = (160, 160)

# Clean up previous merge
if os.path.exists(MERGED_PATH):
    shutil.rmtree(MERGED_PATH)

# Create merged directory structure
for class_name in ['benign', 'malignant', 'normal']:
    os.makedirs(os.path.join(MERGED_PATH, class_name), exist_ok=True)

print(f"✓ Created merged_dataset directory\n")

# Class mapping
CLASS_MAPPING_MAMMO = {
    'benign': 'benign',
    'malignent': 'malignant',
    'normal': 'normal'
}

CLASS_MAPPING_BUSI = {
    'benign': 'benign',
    'malignant': 'malignant',
    'normal': 'normal'
}

# Counter for unique filenames
counter = 0

def process_image(src_path, target_class, target_dir):
    """Process and save image to merged dataset"""
    global counter
    try:
        with Image.open(src_path) as img:
            img = img.convert('RGB')
            img = img.resize(IMAGE_SIZE)
            
            filename = f"{target_class}_{counter:05d}.jpg"
            counter += 1
            
            dst_path = os.path.join(target_dir, target_class, filename)
            img.save(dst_path, 'JPEG')
            return True
    except Exception as e:
        print(f"  ⚠️ Failed to process {src_path}: {e}")
        return False

# Process MAMMO DATASET
print("Processing MAMMO DATASET:")
print("-" * 100)

for source_class, target_class in CLASS_MAPPING_MAMMO.items():
    source_path = os.path.join(MAMMO_PATH, source_class)
    
    if not os.path.exists(source_path):
        print(f"⚠️  {source_class} not found")
        continue
    
    images = [f for f in os.listdir(source_path) 
              if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    
    successful = 0
    for img_name in images:
        img_path = os.path.join(source_path, img_name)
        if process_image(img_path, target_class, MERGED_PATH):
            successful += 1
    
    print(f"  {source_class.upper()}: {successful}/{len(images)} images merged")

print()

# Process BUSI DATASET
print("Processing BUSI DATASET:")
print("-" * 100)

for source_class, target_class in CLASS_MAPPING_BUSI.items():
    source_path = os.path.join(BUSI_PATH, source_class)
    
    if not os.path.exists(source_path):
        print(f"⚠️  {source_class} not found in BUSI")
        continue
    
    images = [f for f in os.listdir(source_path) 
              if f.lower().endswith(('.png', '.jpg', '.jpeg')) and '_mask' not in f.lower()]
    
    successful = 0
    for img_name in images:
        img_path = os.path.join(source_path, img_name)
        if process_image(img_path, target_class, MERGED_PATH):
            successful += 1
    
    print(f"  {source_class.upper()}: {successful}/{len(images)} images merged")

print()

# Print summary
print("MERGED DATASET SUMMARY:")
print("-" * 100)
total_images = 0
for class_name in ['benign', 'malignant', 'normal']:
    count = len(os.listdir(os.path.join(MERGED_PATH, class_name)))
    print(f"  {class_name.upper()}: {count} images")
    total_images += count

print(f"  TOTAL: {total_images} images")
print()

# ============================================================================
# STEP 2: SPLIT DATASET
# ============================================================================
print("STEP 2: Splitting into train/val/test (70/15/15)")
print("-" * 100)

TRAIN_DIR = 'local_train'
VAL_DIR = 'local_val'
TEST_DIR = 'local_test'

# Clean previous splits
for split_dir in [TRAIN_DIR, VAL_DIR, TEST_DIR]:
    if os.path.exists(split_dir):
        shutil.rmtree(split_dir)

# Create split directories
for split_dir in [TRAIN_DIR, VAL_DIR, TEST_DIR]:
    for class_name in ['benign', 'malignant', 'normal']:
        os.makedirs(os.path.join(split_dir, class_name), exist_ok=True)

# Split each class
for class_name in ['benign', 'malignant', 'normal']:
    class_path = os.path.join(MERGED_PATH, class_name)
    images = os.listdir(class_path)
    
    train_imgs, temp_imgs = train_test_split(images, test_size=0.30, random_state=42)
    val_imgs, test_imgs = train_test_split(temp_imgs, test_size=0.50, random_state=42)
    
    print(f"\n{class_name.upper()}: {len(images)} images")
    print(f"  Train: {len(train_imgs)}, Val: {len(val_imgs)}, Test: {len(test_imgs)}")
    
    # Copy to splits
    for img_name in train_imgs:
        src = os.path.join(class_path, img_name)
        dst = os.path.join(TRAIN_DIR, class_name, img_name)
        shutil.copy(src, dst)
    
    for img_name in val_imgs:
        src = os.path.join(class_path, img_name)
        dst = os.path.join(VAL_DIR, class_name, img_name)
        shutil.copy(src, dst)
    
    for img_name in test_imgs:
        src = os.path.join(class_path, img_name)
        dst = os.path.join(TEST_DIR, class_name, img_name)
        shutil.copy(src, dst)

print()

# ============================================================================
# STEP 3: CREATE DATA GENERATORS
# ============================================================================
print("STEP 3: Creating data generators with augmentation")
print("-" * 100)

BATCH_SIZE = 16

train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=40,
    zoom_range=0.4,
    horizontal_flip=True,
    brightness_range=[0.6, 1.4],
    shear_range=0.3,
    fill_mode='reflect'
)

val_test_datagen = ImageDataGenerator(rescale=1./255)

train_generator = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=True
)

val_generator = val_test_datagen.flow_from_directory(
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

class_names = list(train_generator.class_indices.keys())
print(f"✓ Data generators created")
print(f"  Classes: {class_names}")
print(f"  Train: {train_generator.samples}, Val: {val_generator.samples}, Test: {test_generator.samples}")
print()

# ============================================================================
# STEP 4: BUILD & TRAIN MODEL
# ============================================================================
print("STEP 4: Building MobileNetV2 model")
print("-" * 100)

base_model = MobileNetV2(
    input_shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3),
    include_top=False,
    weights='imagenet'
)

base_model.trainable = False

x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(128, activation='relu')(x)
x = Dropout(0.5)(x)
predictions = Dense(len(class_names), activation='softmax')(x)

model = Model(inputs=base_model.input, outputs=predictions)

model.compile(
    optimizer=Adam(learning_rate=1e-4),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

print("✓ Model built\n")

print("TRAINING (Base frozen, 15 epochs)...")
print("-" * 100)

history = model.fit(
    train_generator,
    epochs=15,
    validation_data=val_generator,
    verbose=1
)

print("\n✓ Initial training complete!\n")

print("FINE-TUNING (Unfreezing last 20 layers, 10 epochs)...")
print("-" * 100)

base_model.trainable = True
for layer in base_model.layers[:-20]:
    layer.trainable = False

model.compile(
    optimizer=Adam(learning_rate=1e-5),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

history_ft = model.fit(
    train_generator,
    epochs=10,
    validation_data=val_generator,
    verbose=1
)

print("\n✓ Fine-tuning complete!\n")

# ============================================================================
# STEP 5: EVALUATE & SAVE
# ============================================================================
print("STEP 5: Evaluating and saving model")
print("-" * 100)

test_loss, test_acc = model.evaluate(test_generator, verbose=0)

print(f"\nTest Accuracy: {test_acc * 100:.2f}%")
print(f"Test Loss: {test_loss:.4f}")

# Save model
model.save('breast_cancer_model_merged.h5')
print("\n✓ Model saved: breast_cancer_model_merged.h5")

print()
print("=" * 100)
print("RETRAINING COMPLETE!")
print("=" * 100)
print(f"""
✓ Merged mammo dataset + BUSI dataset
✓ Total training images: {train_generator.samples}
✓ Test Accuracy: {test_acc * 100:.2f}%

CLASS_NAMES FOR app.py:
  CLASS_NAMES = {class_names}

NEXT STEPS:
1. Copy breast_cancer_model_merged.h5 → breast_cancer_model.h5
2. Update app.py with correct CLASS_NAMES
3. Restart Flask server
4. Test frontend!
""")
