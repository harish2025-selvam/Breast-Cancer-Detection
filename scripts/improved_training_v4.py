"""
Breast Cancer Detection Training v4 (FINAL - 90%+ TARGET)
Optimized approach: longer phase 2, no premature early stopping, better augmentation
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import ResNet50V2, DenseNet121
from tensorflow.keras.optimizers import Adam, SGD
from tensorflow.keras.callbacks import ModelCheckpoint, ReduceLROnPlateau
from sklearn.utils.class_weight import compute_class_weight
import json
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix

# ============================================================================
# CONFIGURATION
# ============================================================================
IMAGE_SIZE = (160, 160)
BATCH_SIZE = 16  # Smaller batch = better gradients
CLASS_NAMES = ['benign', 'malignant', 'normal']

TRAIN_DIR = "local_train"
VAL_DIR = "local_val"
TEST_DIR = "local_test"

print("=" * 80)
print("BREAST CANCER DETECTION - FINAL TRAINING v4")
print("Goal: 90%+ Overall Accuracy")
print("=" * 80)

# ============================================================================
# STEP 1: Data Generators with AGGRESSIVE Augmentation
# ============================================================================
print("\nSTEP 1: Creating Data Generators")
print("-" * 80)

# MORE aggressive augmentation to improve generalization
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=30,          # Increased from 25
    zoom_range=0.2,             # Increased from 0.15
    horizontal_flip=True,
    vertical_flip=True,          # Add vertical flip
    brightness_range=[0.7, 1.3], # More aggressive
    fill_mode='reflect',
    width_shift_range=0.15,      # Increased
    height_shift_range=0.15,     # Increased
    shear_range=0.15,            # Add shear
    channel_shift_range=15.0     # Add color shifts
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

print(f"✅ Data generators created (Batch size: {BATCH_SIZE})")

# ============================================================================
# STEP 2: Build DenseNet121 Model (Better than ResNet50V2)
# ============================================================================
print("\nSTEP 2: Building DenseNet121 Model")
print("-" * 80)

# DenseNet121 is better for medical imaging and converges faster
base_model = DenseNet121(
    input_shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3),
    include_top=False,
    weights='imagenet'
)

# Freeze all base model layers initially
base_model.trainable = False

# Simpler, more effective head
model = models.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dense(256, activation='relu', kernel_regularizer=keras.regularizers.l2(0.001)),
    layers.BatchNormalization(),
    layers.Dropout(0.4),
    
    layers.Dense(128, activation='relu', kernel_regularizer=keras.regularizers.l2(0.001)),
    layers.BatchNormalization(),
    layers.Dropout(0.3),
    
    layers.Dense(len(CLASS_NAMES), activation='softmax')
])

print(f"Model parameters: {model.count_params():,}")

# ============================================================================
# STEP 3: Calculate Class Weights
# ============================================================================
print("\nSTEP 3: Calculating Class Weights")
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
# STEP 4: Phase 1 - Transfer Learning
# ============================================================================
print("\nSTEP 4: PHASE 1 - Transfer Learning (40 epochs)")
print("-" * 80)
print("Strategy: Frozen base model, high learning rate")

model.compile(
    optimizer=Adam(learning_rate=1e-3, beta_1=0.9, beta_2=0.999),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

callbacks_phase1 = [
    ModelCheckpoint(
        'breast_cancer_model_phase1.h5',
        monitor='val_accuracy',
        save_best_only=True,
        mode='max',
        verbose=1
    ),
    ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=6,
        min_lr=1e-5,
        verbose=1
    )
]

history1 = model.fit(
    train_generator,
    epochs=40,  # Increased from 30
    validation_data=validation_generator,
    class_weight=class_weights,
    callbacks=callbacks_phase1,
    verbose=1
)

print("✅ Phase 1 complete")

# ============================================================================
# STEP 5: Phase 2 - Careful Fine-tuning with Extended Training
# ============================================================================
print("\nSTEP 5: PHASE 2 - Fine-tuning (30 epochs, no early stopping)")
print("-" * 80)

# Unfreeze ONLY top 30 layers (slightly more aggressive)
trainable_count = 0
for layer in base_model.layers[-30:]:
    layer.trainable = True
    trainable_count += 1

print(f"Unfroze {trainable_count} layers for fine-tuning")

# Lower learning rate
model.compile(
    optimizer=Adam(learning_rate=1e-4, beta_1=0.9, beta_2=0.999),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

callbacks_phase2 = [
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
        min_lr=1e-7,
        verbose=1
    )
]

# NO early stopping - train full 30 epochs
history2 = model.fit(
    train_generator,
    epochs=30,  # Full training, no early stopping
    validation_data=validation_generator,
    class_weight=class_weights,
    callbacks=callbacks_phase2,
    verbose=1
)

print("✅ Phase 2 complete")

# ============================================================================
# STEP 6: Load Best Model and Evaluate
# ============================================================================
print("\nSTEP 6: Loading Best Model for Evaluation")
print("-" * 80)

# Load the best model saved during training
best_model = keras.models.load_model('breast_cancer_model_best.h5')
print("✅ Best model loaded")

# ============================================================================
# STEP 7: Evaluate on Test Set
# ============================================================================
print("\n" + "=" * 80)
print("STEP 7: Test Set Evaluation")
print("=" * 80)

test_generator.reset()
predictions = best_model.predict(test_generator, verbose=0)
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
print("✅ Confusion matrix saved to confusion_matrix_final.png")

# Per-class accuracy
print("\nPer-Class Test Accuracy:")
per_class_acc = {}
for i, cls_name in enumerate(class_labels):
    class_mask = true_labels == i
    if np.sum(class_mask) > 0:
        class_acc = np.sum((predicted_classes == i) & class_mask) / np.sum(class_mask)
        per_class_acc[cls_name] = class_acc
        
        if class_acc >= 0.90:
            status = "✅ EXCELLENT"
        elif class_acc >= 0.85:
            status = "🟢 GOOD"
        elif class_acc >= 0.80:
            status = "🟡 OK"
        else:
            status = "🔴 NEEDS WORK"
        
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
# STEP 8: Save Final Model
# ============================================================================
print("\nSTEP 8: Saving Final Model")
print("-" * 80)

best_model.save('breast_cancer_model.h5')
best_model.save('breast_cancer_model.keras')
print("✅ Final model saved")

# Save metrics
metrics = {
    'overall_accuracy': float(overall_acc),
    'per_class_accuracy': {cls: float(acc) for cls, acc in per_class_acc.items()},
    'test_samples': len(true_labels),
    'test_samples_per_class': {class_labels[i]: int(np.sum(true_labels == i)) 
                               for i in range(len(class_labels))},
    'class_weights': {str(k): float(v) for k, v in class_weights.items()},
    'model_type': 'DenseNet121',
    'training_version': 'v4'
}

with open('training_metrics.json', 'w') as f:
    json.dump(metrics, f, indent=2)

print("✅ Metrics saved to training_metrics.json")

# ============================================================================
# FINAL VERDICT
# ============================================================================
print("\n" + "=" * 80)
print("TRAINING COMPLETE - FINAL RESULTS")
print("=" * 80)

if overall_acc >= 0.95:
    print(f"\n🎉 EXCELLENT! Accuracy: {overall_acc*100:.2f}%")
    print("   Far exceeds the 90% target!")
elif overall_acc >= 0.90:
    print(f"\n🎊 TARGET ACHIEVED! Accuracy: {overall_acc*100:.2f}%")
    print("   Successfully reached 90%+ goal!")
elif overall_acc >= 0.85:
    print(f"\n✅ GOOD RESULT! Accuracy: {overall_acc*100:.2f}%")
    print("   Close to target, further refinement possible")
else:
    print(f"\n⚠️  Accuracy: {overall_acc*100:.2f}%")
    print("   Still needs improvement")

print(f"\nTarget: 90%+ ({'ACHIEVED ✅' if overall_acc >= 0.90 else 'IN PROGRESS...'})")
print("=" * 80 + "\n")

# Summary comparison
print("\n" + "=" * 80)
print("PROGRESS SUMMARY")
print("=" * 80)
print(f"Original Accuracy:      69-70% ❌")
print(f"v2 Result:              59.72% ❌ (failed)")
print(f"v3 Result:              79.62% ⚠️  (good progress)")
print(f"v4 Result:              {overall_acc*100:.2f}% {'✅' if overall_acc >= 0.90 else '🚀'}")
print("=" * 80 + "\n")
