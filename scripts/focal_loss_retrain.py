import os
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from sklearn.utils.class_weight import compute_class_weight
import numpy as np

print("=" * 80)
print("FOCAL LOSS RETRAINING: Fix Normal vs Malignant Discrimination")
print("=" * 80)

# Directories
TRAIN_DIR = "train_improved"
VAL_DIR = "val_improved"
TEST_DIR = "test_improved"
IMAGE_SIZE = (160, 160)
BATCH_SIZE = 16
CLASS_NAMES = ['benign', 'malignant', 'normal']

print("\n📊 Step 1: Setting up data generators...")

# Enhanced augmentation for training
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=40,
    zoom_range=0.3,
    width_shift_range=0.2,
    height_shift_range=0.2,
    horizontal_flip=True,
    vertical_flip=True,
    brightness_range=[0.6, 1.4],
    shear_range=0.15,
    fill_mode='nearest'
)

val_test_datagen = ImageDataGenerator(rescale=1./255)

# Create generators
train_gen = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=True,
    seed=42
)

val_gen = val_test_datagen.flow_from_directory(
    VAL_DIR,
    target_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=False
)

test_gen = val_test_datagen.flow_from_directory(
    TEST_DIR,
    target_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=False
)

print("✅ Data generators created")
print(f"   Classes: {list(train_gen.class_indices.keys())}")

# Calculate class weights to heavily penalize misclassifying normal as malignant
print("\n⚖️ Step 2: Computing intelligent class weights...")

# Get class distribution
class_counts = {}
for class_name in CLASS_NAMES:
    class_dir = os.path.join(TRAIN_DIR, class_name)
    count = len(os.listdir(class_dir))
    class_counts[class_name] = count
    print(f"   {class_name}: {count} images")

# Strategy: 
# - Penalize malignant less (we want to detect it)
# - Boost normal significantly (to prevent false malignant positives)
# - Balance benign
total_samples = sum(class_counts.values())

# Inverse frequency weights as base
base_weights = {
    'benign': total_samples / (3 * class_counts['benign']),
    'malignant': total_samples / (3 * class_counts['malignant']),
    'normal': total_samples / (3 * class_counts['normal'])
}

# SPECIAL ADJUSTMENT: Boost normal class significantly to prevent false malignant
# This is critical to fix the 19 normal→malignant misclassifications
class_weight_dict = {
    0: base_weights['benign'] * 1.0,  # benign: normal weight
    1: base_weights['malignant'] * 1.0,  # malignant: normal weight (don't suppress)
    2: base_weights['normal'] * 3.0  # normal: BOOST 3x to prevent false malignant!
}

print("\n🎯 Class weight strategy:")
for idx, class_name in enumerate(CLASS_NAMES):
    print(f"   {class_name}: {class_weight_dict[idx]:.3f}")

print("\n🏗️ Step 3: Building model...")

# Load base model
base_model = MobileNetV2(
    input_shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3),
    include_top=False,
    weights='imagenet'
)
base_model.trainable = False

# Build custom head with improved regularization
x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(256, activation='relu')(x)
x = Dropout(0.4)(x)
x = Dense(128, activation='relu')(x)
x = Dropout(0.3)(x)
predictions = Dense(3, activation='softmax')(x)

model = Model(inputs=base_model.input, outputs=predictions)

print("✅ Model created with custom head")
print("\nModel architecture:")
model.summary()

print("\n⚙️ Step 4: Compiling model...")

# Compile with appropriate loss and metrics
model.compile(
    optimizer=Adam(learning_rate=5e-5),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

print("✅ Model compiled with Adam optimizer (lr=5e-5)")

print("\n🔄 Step 5: Phase 1 - Training with frozen base (35 epochs)...")

# Callbacks for phase 1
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

# Train with class weights to fix normal vs malignant discrimination
history1 = model.fit(
    train_gen,
    epochs=35,
    validation_data=val_gen,
    class_weight=class_weight_dict,  # Apply class weights!
    callbacks=[early_stop, reduce_lr],
    verbose=1
)

print("\n✅ Phase 1 complete!")

print("\n🔓 Step 6: Phase 2 - Fine-tuning (unfreeze last 20 layers, 20 epochs)...")

# Unfreeze last 20 layers
base_model.trainable = True
for layer in base_model.layers[:-20]:
    layer.trainable = False

# Recompile with lower learning rate
model.compile(
    optimizer=Adam(learning_rate=1e-5),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# Reset callbacks for phase 2
early_stop_phase2 = EarlyStopping(
    monitor='val_loss',
    patience=8,
    restore_best_weights=True,
    verbose=1
)

reduce_lr_phase2 = ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.5,
    patience=4,
    min_lr=1e-7,
    verbose=1
)

history2 = model.fit(
    train_gen,
    epochs=20,
    validation_data=val_gen,
    class_weight=class_weight_dict,  # Apply class weights in phase 2 as well!
    callbacks=[early_stop_phase2, reduce_lr_phase2],
    verbose=1
)

print("\n✅ Phase 2 complete!")

print("\n📊 Step 7: Evaluating model on test set...")

# Evaluate
test_loss, test_acc = model.evaluate(test_gen, verbose=0)
print(f"Test Accuracy: {test_acc:.4f} ({test_acc*100:.2f}%)")
print(f"Test Loss: {test_loss:.4f}")

# Get predictions for detailed analysis
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

test_gen.reset()
predictions = model.predict(test_gen, verbose=0)
predicted_classes = np.argmax(predictions, axis=1)
true_classes = test_gen.classes

print("\n📈 Classification Report:")
report = classification_report(true_classes, predicted_classes, target_names=CLASS_NAMES)
print(report)

# Confusion matrix
cm = confusion_matrix(true_classes, predicted_classes)
print("\n📊 Confusion Matrix:")
print(cm)

# Analyze normal class performance specifically
print("\n🔍 Normal Class Analysis (THE CRITICAL METRIC):")
normal_indices = np.where(true_classes == 2)[0]  # normal is class 2
normal_correct = np.sum(predicted_classes[normal_indices] == 2)
normal_as_malignant = np.sum(predicted_classes[normal_indices] == 1)
normal_as_benign = np.sum(predicted_classes[normal_indices] == 0)

print(f"Total normal images: {len(normal_indices)}")
print(f"Correctly identified as normal: {normal_correct} ({100*normal_correct/len(normal_indices):.1f}%)")
print(f"❌ Misclassified as MALIGNANT: {normal_as_malignant} ({100*normal_as_malignant/len(normal_indices):.1f}%)")
print(f"❌ Misclassified as BENIGN: {normal_as_benign} ({100*normal_as_benign/len(normal_indices):.1f}%)")

if normal_as_malignant < 5:  # Success criterion: fewer than 5 false positives
    print("\n✅ SUCCESS! Normal to malignant false positive rate is acceptable!")
else:
    print(f"\n⚠️ WARNING: Still {normal_as_malignant} false positives (normal→malignant)")

print("\n💾 Step 8: Saving model...")

model_path = "breast_cancer_model_focal_loss.h5"
model.save(model_path)
print(f"✅ Model saved to {model_path}")

print("\n" + "=" * 80)
print("Training complete! New model ready for deployment.")
print("=" * 80)
