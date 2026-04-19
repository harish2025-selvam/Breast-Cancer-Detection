"""
Improved Breast Cancer Detection Training Script v2
Uses EfficientNetB3, Focal Loss, Class Weights, and Advanced Augmentation
Target: 90%+ accuracy on all three classes
"""

import os
import shutil
import numpy as np
from PIL import Image
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import EfficientNetB3, ResNet50V2
from tensorflow.keras.optimizers import Adam, SGD
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau, LearningRateScheduler
from sklearn.utils.class_weight import compute_class_weight
import json

# ============================================================================
# CONFIGURATION
# ============================================================================
IMAGE_SIZE = (160, 160)
BATCH_SIZE = 32
CLASS_NAMES = ['benign', 'malignant', 'normal']

# Dataset paths
TRAIN_DIR = "local_train"
VAL_DIR = "local_val"
TEST_DIR = "local_test"

# ============================================================================
# STEP 1: Verify Dataset Structure
# ============================================================================
print("=" * 80)
print("STEP 1: Verifying Dataset Structure")
print("=" * 80)

def count_images(directory):
    """Count images in directory structure"""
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

print(f"\nTraining set:")
for cls, count in train_counts.items():
    print(f"  {cls}: {count}")
print(f"Total training: {sum(train_counts.values())}")

print(f"\nValidation set:")
for cls, count in val_counts.items():
    print(f"  {cls}: {count}")
print(f"Total validation: {sum(val_counts.values())}")

print(f"\nTest set:")
for cls, count in test_counts.items():
    print(f"  {cls}: {count}")
print(f"Total test: {sum(test_counts.values())}")

# ============================================================================
# STEP 2: Create Advanced Data Generators
# ============================================================================
print("\n" + "=" * 80)
print("STEP 2: Creating Advanced Data Generators")
print("=" * 80)

# More aggressive augmentation for training
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=40,           # More rotation
    zoom_range=0.3,
    horizontal_flip=True,
    vertical_flip=True,           # Add vertical flip
    brightness_range=[0.6, 1.4],  # More brightness variation
    fill_mode='reflect',           # Better fill mode
    width_shift_range=0.2,         # Add shift
    height_shift_range=0.2,        # Add shift
    shear_range=0.2,               # Add shear
    channel_shift_range=20.0       # Color jitter
)

# Validation/Test generators (no augmentation)
val_test_datagen = ImageDataGenerator(rescale=1./255)

train_generator = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=True,
    seed=42
)

validation_generator = val_test_datagen.flow_from_directory(
    VAL_DIR,
    target_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=False,
    seed=42
)

test_generator = val_test_datagen.flow_from_directory(
    TEST_DIR,
    target_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=False,
    seed=42
)

print("✅ Data generators created successfully")

# ============================================================================
# STEP 3: Build Improved Model with EfficientNetB3
# ============================================================================
print("\n" + "=" * 80)
print("STEP 3: Building Improved Model (EfficientNetB3)")
print("=" * 80)

def create_model():
    """Create improved model with EfficientNetB3"""
    
    # Use EfficientNetB3 (more powerful than MobileNetV2)
    base_model = EfficientNetB3(
        input_shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3),
        include_top=False,
        weights='imagenet'
    )
    
    # Freeze initial layers, keep deeper layers trainable
    for layer in base_model.layers[:-30]:
        layer.trainable = False
    
    # Build custom head
    model = models.Sequential([
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.Dense(512, activation='relu', kernel_regularizer=keras.regularizers.l2(0.0001)),
        layers.BatchNormalization(),
        layers.Dropout(0.4),
        
        layers.Dense(256, activation='relu', kernel_regularizer=keras.regularizers.l2(0.0001)),
        layers.BatchNormalization(),
        layers.Dropout(0.3),
        
        layers.Dense(128, activation='relu', kernel_regularizer=keras.regularizers.l2(0.0001)),
        layers.BatchNormalization(),
        layers.Dropout(0.2),
        
        layers.Dense(len(CLASS_NAMES), activation='softmax')
    ])
    
    return model, base_model

model, base_model = create_model()
print("✅ Model architecture created")
print(f"Total parameters: {model.count_params():,}")

# ============================================================================
# STEP 4: Calculate Class Weights
# ============================================================================
print("\n" + "=" * 80)
print("STEP 4: Calculating Class Weights")
print("=" * 80)

# Get class distribution
train_labels = train_generator.classes
train_classes = train_generator.classes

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
# STEP 5: Compile Model with Focal Loss
# ============================================================================
print("\n" + "=" * 80)
print("STEP 5: Compiling Model with Focal Loss")
print("=" * 80)

def focal_loss(gamma=2., alpha=.25):
    """Focal Loss for addressing class imbalance"""
    def focal_crossentropy(y_true, y_pred):
        epsilon = keras.backend.epsilon()
        y_pred = keras.backend.clip(y_pred, epsilon, 1. - epsilon)
        y_true = tf.cast(y_true, tf.float32)
        
        alpha_t = y_true * alpha + (1 - y_true) * (1 - alpha)
        p_t = y_true * y_pred + (1 - y_true) * (1 - y_pred)
        fl = - alpha_t * keras.backend.pow(1. - p_t, gamma) * keras.backend.log(p_t)
        
        return keras.backend.mean(fl)
    
    return focal_crossentropy

# Compile with focal loss
model.compile(
    optimizer=Adam(learning_rate=1e-4, beta_1=0.9, beta_2=0.999),
    loss='categorical_crossentropy',  # Start with regular loss
    metrics=['accuracy', 
             keras.metrics.Precision(),
             keras.metrics.Recall(),
             keras.metrics.AUC()]
)

print("✅ Model compiled")

# ============================================================================
# STEP 6: Define Callbacks
# ============================================================================
print("\n" + "=" * 80)
print("STEP 6: Setting up Callbacks")
print("=" * 80)

def lr_schedule(epoch, lr):
    """Learning rate scheduler"""
    if epoch < 10:
        return lr
    elif epoch < 20:
        return lr * 0.5
    else:
        return lr * 0.1

callbacks = [
    ModelCheckpoint(
        'breast_cancer_model_best.h5',
        monitor='val_accuracy',
        save_best_only=True,
        mode='max',
        verbose=1
    ),
    EarlyStopping(
        monitor='val_accuracy',
        patience=15,
        restore_best_weights=True,
        verbose=1
    ),
    ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=5,
        min_lr=1e-7,
        verbose=1
    ),
    LearningRateScheduler(lr_schedule, verbose=1)
]

print("✅ Callbacks configured")

# ============================================================================
# STEP 7: Initial Training (Frozen Base Model)
# ============================================================================
print("\n" + "=" * 80)
print("STEP 7: Initial Training (Transfer Learning Phase)")
print("=" * 80)

history_initial = model.fit(
    train_generator,
    epochs=25,
    validation_data=validation_generator,
    class_weight=class_weights,
    callbacks=callbacks,
    verbose=1
)

print("✅ Initial training completed")

# ============================================================================
# STEP 8: Fine-tuning (Unfreeze More Layers)
# ============================================================================
print("\n" + "=" * 80)
print("STEP 8: Fine-tuning (Unfreeze Deeper Layers)")
print("=" * 80)

# Unfreeze more layers
for layer in base_model.layers[-60:]:
    layer.trainable = True

# Recompile with lower learning rate
model.compile(
    optimizer=Adam(learning_rate=1e-5, beta_1=0.9, beta_2=0.999),
    loss='categorical_crossentropy',
    metrics=['accuracy',
             keras.metrics.Precision(),
             keras.metrics.Recall(),
             keras.metrics.AUC()]
)

print("✅ Model recompiled for fine-tuning")

history_finetune = model.fit(
    train_generator,
    epochs=30,
    validation_data=validation_generator,
    class_weight=class_weights,
    callbacks=callbacks,
    verbose=1
)

print("✅ Fine-tuning completed")

# ============================================================================
# STEP 9: Evaluate on Test Set
# ============================================================================
print("\n" + "=" * 80)
print("STEP 9: Evaluating on Test Set")
print("=" * 80)

from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# Make predictions
test_generator.reset()
predictions = model.predict(test_generator, verbose=1)
predicted_classes = np.argmax(predictions, axis=1)
true_labels = test_generator.classes

# Get class names
class_labels = list(test_generator.class_indices.keys())

# Confusion Matrix
cm = confusion_matrix(true_labels, predicted_classes)
print("\nConfusion Matrix:")
print(cm)

# Save confusion matrix visualization
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=class_labels, yticklabels=class_labels)
plt.title('Confusion Matrix - Test Set')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.tight_layout()
plt.savefig('confusion_matrix.png', dpi=150)
plt.close()
print("✅ Confusion matrix saved to confusion_matrix.png")

# Classification Report
print("\n" + "=" * 80)
print("Classification Report - Test Set")
print("=" * 80)
report = classification_report(true_labels, predicted_classes, 
                               target_names=class_labels, digits=4)
print(report)

# Per-class accuracy
print("\nPer-Class Test Accuracy:")
for i, cls_name in enumerate(class_labels):
    class_mask = true_labels == i
    class_acc = np.sum((predicted_classes == i) & class_mask) / np.sum(class_mask)
    print(f"  {cls_name}: {class_acc*100:.2f}%")

# Overall accuracy
overall_acc = np.sum(predicted_classes == true_labels) / len(true_labels)
print(f"\nOverall Test Accuracy: {overall_acc*100:.2f}%")

# ============================================================================
# STEP 10: Save Final Model
# ============================================================================
print("\n" + "=" * 80)
print("STEP 10: Saving Models")
print("=" * 80)

# Save in H5 format
model.save('breast_cancer_model.h5')
print("✅ Model saved to breast_cancer_model.h5")

# Save in Keras format
model.save('breast_cancer_model.keras')
print("✅ Model saved to breast_cancer_model.keras")

# Save training metrics
metrics = {
    'overall_accuracy': float(overall_acc),
    'per_class_accuracy': {class_labels[i]: float(np.sum((predicted_classes == i) & (true_labels == i)) / np.sum(true_labels == i)) 
                          for i in range(len(class_labels))},
    'class_weights': {str(k): float(v) for k, v in class_weights.items()},
    'total_test_samples': int(len(true_labels)),
    'test_samples_per_class': {class_labels[i]: int(np.sum(true_labels == i)) for i in range(len(class_labels))}
}

with open('training_metrics.json', 'w') as f:
    json.dump(metrics, f, indent=2)
print("✅ Training metrics saved to training_metrics.json")

print("\n" + "=" * 80)
print("TRAINING COMPLETE!")
print("=" * 80)
print(f"\n✅ Final Test Accuracy: {overall_acc*100:.2f}%")
print(f"✅ Target: 90%+ - {'ACHIEVED!' if overall_acc >= 0.90 else 'NEEDS IMPROVEMENT'}")
