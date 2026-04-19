import os
import tensorflow as tf
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix

print("=" * 80)
print("NORMAL CLASS ENHANCEMENT: Fix False Malignant Positives")
print("=" * 80)

# Directories
TRAIN_DIR = "train_improved"
VAL_DIR = "val_improved"
TEST_DIR = "test_improved"
IMAGE_SIZE = (160, 160)
BATCH_SIZE = 16
CLASS_NAMES = ['benign', 'malignant', 'normal']

print("\n📊 Step 1: Setting up data generators...")

# Enhanced augmentation for training - SPECIAL focus on normal class
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=45,  # Increased from 40
    zoom_range=0.35,    # Increased from 0.3
    width_shift_range=0.25,  # Increased from 0.2
    height_shift_range=0.25, # Increased from 0.2
    horizontal_flip=True,
    vertical_flip=True,
    brightness_range=[0.5, 1.5],  # Widened from [0.6, 1.4]
    shear_range=0.2,  # Increased from 0.15
    fill_mode='nearest'
)

val_test_datagen = ImageDataGenerator(rescale=1./255)

train_gen = train_datagen.flow_from_directory(
    TRAIN_DIR, target_size=IMAGE_SIZE, batch_size=BATCH_SIZE, 
    class_mode='categorical', shuffle=True, seed=42
)

val_gen = val_test_datagen.flow_from_directory(
    VAL_DIR, target_size=IMAGE_SIZE, batch_size=BATCH_SIZE,
    class_mode='categorical', shuffle=False
)

test_gen = val_test_datagen.flow_from_directory(
    TEST_DIR, target_size=IMAGE_SIZE, batch_size=BATCH_SIZE,
    class_mode='categorical', shuffle=False
)

print("✅ Data generators created")

# Calculate class weights - HEAVILY boost normal to prevent false malignant
print("\n⚖️ Step 2: Computing class weights (FOCUS: prevent false malignant)...")

class_counts = {}
for class_name in CLASS_NAMES:
    count = len(os.listdir(os.path.join(TRAIN_DIR, class_name)))
    class_counts[class_name] = count
    print(f"   {class_name}: {count} images")

total = sum(class_counts.values())

# CRITICAL STRATEGY:
# The problem: 19-22 normal images are being classified as malignant
# Solution: Give massive weight to normal class to learn its features better
# This will penalize getting normal wrong MORE than malignant
class_weight_dict = {
    0: 1.0,      # benign: baseline
    1: 1.0,      # malignant: keep at 1.0 (don't suppress it)
    2: 5.0       # normal: BOOST 5x to aggressively learn normal features!
}

print("\n🎯 Class weight strategy:")
for idx, name in enumerate(CLASS_NAMES):
    print(f"   {name}: {class_weight_dict[idx]:.1f}")

print("\n🏗️ Step 3: Building model...")

base_model = MobileNetV2(
    input_shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3),
    include_top=False, weights='imagenet'
)
base_model.trainable = False

x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(256, activation='relu')(x)
x = Dropout(0.4)(x)
x = Dense(128, activation='relu')(x)
x = Dropout(0.3)(x)
predictions = Dense(3, activation='softmax')(x)

model = Model(inputs=base_model.input, outputs=predictions)

print("✅ Model created")

print("\n⚙️ Step 4: Compiling...")
model.compile(optimizer=Adam(learning_rate=5e-5), loss='categorical_crossentropy',
              metrics=['accuracy'])
print("✅ Model compiled")

print("\n🔄 Step 5: Phase 1 - Frozen base training (35 epochs)...")

history1 = model.fit(
    train_gen, epochs=35, validation_data=val_gen,
    class_weight=class_weight_dict,
    callbacks=[
        EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-7, verbose=0)
    ], verbose=1
)

print("\n✅ Phase 1 complete!")

print("\n🔓 Step 6: Phase 2 - Fine-tuning (last 20 layers, 20 epochs)...")

base_model.trainable = True
for layer in base_model.layers[:-20]:
    layer.trainable = False

model.compile(optimizer=Adam(learning_rate=1e-5), loss='categorical_crossentropy',
              metrics=['accuracy'])

history2 = model.fit(
    train_gen, epochs=20, validation_data=val_gen,
    class_weight=class_weight_dict,
    callbacks=[
        EarlyStopping(monitor='val_loss', patience=8, restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=4, min_lr=1e-7, verbose=0)
    ], verbose=1
)

print("\n✅ Phase 2 complete!")

print("\n💾 Step 7: Saving model...")
model_path = "breast_cancer_model_normal_enhanced.h5"
model.save(model_path)
print(f"✅ Model saved to {model_path}")

print("\n📊 Step 8: Evaluating on test set...")
test_loss, test_acc = model.evaluate(test_gen, verbose=0)
print(f"Test Accuracy: {test_acc*100:.2f}%")

# Get predictions for normal class analysis
test_gen.reset()
predictions = model.predict(test_gen, verbose=0)
predicted_classes = np.argmax(predictions, axis=1)
true_classes = test_gen.classes

# CRITICAL: Analyze normal class performance
normal_indices = np.where(true_classes == 2)[0]
normal_correct = np.sum(predicted_classes[normal_indices] == 2)
normal_as_malignant = np.sum(predicted_classes[normal_indices] == 1)
normal_as_benign = np.sum(predicted_classes[normal_indices] == 0)

print("\n" + "=" * 80)
print("🔍 CRITICAL ANALYSIS: NORMAL CLASS PERFORMANCE")
print("=" * 80)
print(f"Total normal test images: {len(normal_indices)}")
print(f"✅ Correctly identified as NORMAL: {normal_correct} ({100*normal_correct/len(normal_indices):.1f}%)")
print(f"❌ Misclassified as MALIGNANT: {normal_as_malignant} ({100*normal_as_malignant/len(normal_indices):.1f}%)")
print(f"❌ Misclassified as BENIGN: {normal_as_benign} ({100*normal_as_benign/len(normal_indices):.1f}%)")

if normal_as_malignant <= 5:
    print("\n✅ SUCCESS! False positive rate is acceptable (<10%)")
elif normal_as_malignant <= 10:
    print("\n⚠️ PARTIAL SUCCESS - False positive rate improved but still needs work")
else:
    print("\n❌ FAILURE - Too many normal→malignant false positives")

print("\n" + "=" * 80)
print("Training complete!")
print("=" * 80)
