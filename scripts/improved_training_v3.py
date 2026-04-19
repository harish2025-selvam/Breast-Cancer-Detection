"""
Improved Breast Cancer Detection Training v3 (STABLE VERSION)
Fixed approach with more conservative fine-tuning and better LR management
Target: 90%+ accuracy on all three classes
"""

import os
import numpy as np
from PIL import Image
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import ResNet50V2
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from sklearn.utils.class_weight import compute_class_weight
import json
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix

# ============================================================================
# CONFIGURATION
# ============================================================================
IMAGE_SIZE = (160, 160)
BATCH_SIZE = 32
CLASS_NAMES = ['benign', 'malignant', 'normal']

TRAIN_DIR = "local_train"
VAL_DIR = "local_val"
TEST_DIR = "local_test"

print("=" * 80)
print("BREAST CANCER DETECTION - IMPROVED TRAINING v3")
print("=" * 80)

# ============================================================================
# STEP 1: Data Verification
# ============================================================================
print("\nSTEP 1: Dataset Verification")
print("-" * 80)

def count_images(directory):
    counts = {}
    for class_name in CLASS_NAMES:
        class_path = os.path.join(directory, class_name)
        if os.path.exists(class_path):
            count = len([f for f in os.listdir(class_path) 
                        if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
            counts[class_name] = count
        else:
            counts[class_name] = 0
    return counts

train_counts = count_images(TRAIN_DIR)
val_counts = count_images(VAL_DIR)
test_counts = count_images(TEST_DIR)

print(f"Training: {sum(train_counts.values())} images")
print(f"  Benign: {train_counts['benign']}, Malignant: {train_counts['malignant']}, Normal: {train_counts['normal']}")
print(f"Validation: {sum(val_counts.values())} images")
print(f"Test: {sum(test_counts.values())} images")

# ============================================================================
# STEP 2: Data Generators with Smart Augmentation
# ============================================================================
print("\nSTEP 2: Creating Data Generators")
print("-" * 80)

train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=25,
    zoom_range=0.15,
    horizontal_flip=True,
    brightness_range=[0.8, 1.2],
    fill_mode='nearest',
    width_shift_range=0.1,
    height_shift_range=0.1
)

val_test_datagen = ImageDataGenerator(rescale=1./255)

train_generator = train_datagen.flow_from_directory(
    TRAIN_DIR, target_size=IMAGE_SIZE, batch_size=BATCH_SIZE,
    class_mode='categorical', shuffle=True, seed=42
)

validation_generator = val_test_datagen.flow_from_directory(
    VAL_DIR, target_size=IMAGE_SIZE, batch_size=BATCH_SIZE,
    class_mode='categorical', shuffle=False, seed=42
)

test_generator = val_test_datagen.flow_from_directory(
    TEST_DIR, target_size=IMAGE_SIZE, batch_size=BATCH_SIZE,
    class_mode='categorical', shuffle=False, seed=42
)

print(f"✅ Data generators created")

# ============================================================================
# STEP 3: Build Model with ResNet50V2 (Better than EfficientNetB3)
# ============================================================================
print("\nSTEP 3: Building Model")
print("-" * 80)

# Use ResNet50V2 (more stable, better for medical imaging)
base_model = ResNet50V2(
    input_shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3),
    include_top=False,
    weights='imagenet'
)

# Freeze ALL base model layers initially
base_model.trainable = False

# Build custom head
model = models.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dense(256, activation='relu', kernel_regularizer=keras.regularizers.l2(0.0001)),
    layers.BatchNormalization(),
    layers.Dropout(0.3),
    
    layers.Dense(128, activation='relu', kernel_regularizer=keras.regularizers.l2(0.0001)),
    layers.BatchNormalization(),
    layers.Dropout(0.2),
    
    layers.Dense(len(CLASS_NAMES), activation='softmax')
])

print(f"Model parameters: {model.count_params():,}")

# ============================================================================
# STEP 4: Calculate Class Weights
# ============================================================================
print("\nSTEP 4: Calculating Class Weights")
print("-" * 80)

train_labels = train_generator.classes
class_weights_dict = compute_class_weight(
    'balanced',
    classes=np.unique(train_labels),
    y=train_labels
)
class_weights = {i: class_weights_dict[i] for i in range(len(CLASS_NAMES))}

print("Class weights:")
for i, cls_name in enumerate(CLASS_NAMES):
    print(f"  {cls_name}: {class_weights[i]:.3f}")

# ============================================================================
# STEP 5: Compile Model
# ============================================================================
print("\nSTEP 5: Compiling Model")
print("-" * 80)

model.compile(
    optimizer=Adam(learning_rate=1e-3, beta_1=0.9, beta_2=0.999),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

print("✅ Model compiled")

# ============================================================================
# STEP 6: Phase 1 - Transfer Learning (Frozen Base)
# ============================================================================
print("\nSTEP 6: PHASE 1 - Transfer Learning (30 epochs)")
print("-" * 80)
print("Strategy: Frozen base model, adapt top layers only")
print("Learning rate: 1e-3 (aggressive initial learning)")

callbacks_phase1 = [
    ModelCheckpoint(
        'breast_cancer_model_best.h5',
        monitor='val_accuracy',
        save_best_only=True,
        mode='max',
        verbose=1
    ),
    ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=5,
        min_lr=1e-5,
        verbose=1
    )
]

history1 = model.fit(
    train_generator,
    epochs=30,
    validation_data=validation_generator,
    class_weight=class_weights,
    callbacks=callbacks_phase1,
    verbose=1
)

print("✅ Phase 1 complete")

# ============================================================================
# STEP 7: Phase 2 - Fine-tune Top Layers Only
# ============================================================================
print("\nSTEP 7: PHASE 2 - Fine-tuning (Top layers only, 20 epochs)")
print("-" * 80)

# Unfreeze ONLY top 20 layers (more conservative)
for layer in base_model.layers[-20:]:
    layer.trainable = True

# Recompile with MUCH lower learning rate
model.compile(
    optimizer=Adam(learning_rate=1e-5, beta_1=0.9, beta_2=0.999),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

print("Strategy: Unfreeze top 20 layers, use very low learning rate")
print("Learning rate: 1e-5 (careful fine-tuning)")

callbacks_phase2 = [
    ModelCheckpoint(
        'breast_cancer_model_best.h5',
        monitor='val_accuracy',
        save_best_only=True,
        mode='max',
        verbose=1
    ),
    EarlyStopping(
        monitor='val_accuracy',
        patience=10,
        restore_best_weights=True,
        verbose=1
    ),
    ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=4,
        min_lr=1e-7,
        verbose=1
    )
]

history2 = model.fit(
    train_generator,
    epochs=20,
    validation_data=validation_generator,
    class_weight=class_weights,
    callbacks=callbacks_phase2,
    verbose=1
)

print("✅ Phase 2 complete")

# ============================================================================
# STEP 8: Evaluate on Test Set
# ============================================================================
print("\n" + "=" * 80)
print("STEP 8: Test Set Evaluation")
print("=" * 80)

test_generator.reset()
predictions = model.predict(test_generator, verbose=0)
predicted_classes = np.argmax(predictions, axis=1)
true_labels = test_generator.classes

class_labels = list(test_generator.class_indices.keys())

# Confusion Matrix
cm = confusion_matrix(true_labels, predicted_classes)
print("\nConfusion Matrix:")
print(cm)

# Visualize
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=class_labels, yticklabels=class_labels)
plt.title('Confusion Matrix - Test Set')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.tight_layout()
plt.savefig('confusion_matrix_final.png', dpi=150)
plt.close()
print("✅ Confusion matrix saved")

# Per-class accuracy
print("\nPer-Class Test Accuracy:")
per_class_acc = {}
for i, cls_name in enumerate(class_labels):
    class_mask = true_labels == i
    if np.sum(class_mask) > 0:
        class_acc = np.sum((predicted_classes == i) & class_mask) / np.sum(class_mask)
        per_class_acc[cls_name] = class_acc
        status = "✅" if class_acc >= 0.90 else "⚠️"
        print(f"  {status} {cls_name:12s}: {class_acc*100:6.2f}%")

# Overall accuracy
overall_acc = np.sum(predicted_classes == true_labels) / len(true_labels)
print(f"\n{'='*80}")
print(f"Overall Test Accuracy: {overall_acc*100:.2f}%")
print(f"{'='*80}")

# Classification Report
print("\nDetailed Classification Report:")
print(classification_report(true_labels, predicted_classes,
                           target_names=class_labels, digits=4))

# ============================================================================
# STEP 9: Save Models
# ============================================================================
print("\nSTEP 9: Saving Models")
print("-" * 80)

model.save('breast_cancer_model.h5')
model.save('breast_cancer_model.keras')
print("✅ Models saved")

# Save metrics
metrics = {
    'overall_accuracy': float(overall_acc),
    'per_class_accuracy': {cls: float(acc) for cls, acc in per_class_acc.items()},
    'test_samples': len(true_labels),
    'test_samples_per_class': {class_labels[i]: int(np.sum(true_labels == i)) 
                               for i in range(len(class_labels))},
    'class_weights': {str(k): float(v) for k, v in class_weights.items()}
}

with open('training_metrics.json', 'w') as f:
    json.dump(metrics, f, indent=2)

print("✅ Metrics saved")

# ============================================================================
# FINAL VERDICT
# ============================================================================
print("\n" + "=" * 80)
print("TRAINING COMPLETE")
print("=" * 80)

if overall_acc >= 0.95:
    print(f"\n🎉 EXCELLENT! Accuracy: {overall_acc*100:.2f}%")
elif overall_acc >= 0.90:
    print(f"\n🎊 TARGET ACHIEVED! Accuracy: {overall_acc*100:.2f}%")
elif overall_acc >= 0.85:
    print(f"\n✅ GOOD RESULT! Accuracy: {overall_acc*100:.2f}%")
else:
    print(f"\n⚠️  Accuracy: {overall_acc*100:.2f}% (Needs improvement)")

print(f"\nTarget: 90%+ ({'ACHIEVED' if overall_acc >= 0.90 else 'IN PROGRESS'})")
print("=" * 80 + "\n")
