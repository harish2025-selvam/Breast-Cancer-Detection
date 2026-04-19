"""
Post-Training Validation Script
Automatically runs after training to validate the new model
"""

import os
import json
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

print("=" * 80)
print("POST-TRAINING VALIDATION")
print("=" * 80)

# Configuration
IMAGE_SIZE = (160, 160)
BATCH_SIZE = 32
TEST_DIR = "local_test"
CLASS_NAMES = ['benign', 'malignant', 'normal']

# Check if model exists
if not os.path.exists('breast_cancer_model.h5'):
    print("❌ Model not found! Training may not have completed.")
    exit(1)

print("✅ Loading trained model...")
model = load_model('breast_cancer_model.h5')

# Create test generator
print("✅ Loading test data...")
test_datagen = ImageDataGenerator(rescale=1./255)
test_generator = test_datagen.flow_from_directory(
    TEST_DIR,
    target_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=False
)

print(f"✅ Test set: {len(test_generator)} batches")

# Make predictions
print("✅ Running predictions on test set...")
test_generator.reset()
predictions = model.predict(test_generator, verbose=0)
predicted_classes = np.argmax(predictions, axis=1)
true_labels = test_generator.classes

# Get class names in order
class_labels = list(test_generator.class_indices.keys())

print("\n" + "=" * 80)
print("RESULTS")
print("=" * 80)

# Overall accuracy
overall_acc = np.sum(predicted_classes == true_labels) / len(true_labels)
print(f"\n📊 Overall Test Accuracy: {overall_acc*100:.2f}%")

# Per-class accuracy
print("\n📈 Per-Class Accuracy:")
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

# Confusion matrix
print("\n" + "=" * 80)
print("CONFUSION MATRIX")
print("=" * 80)

cm = confusion_matrix(true_labels, predicted_classes)
print("\nRaw confusion matrix:")
print(cm)

# Visualize confusion matrix
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=class_labels, yticklabels=class_labels,
            cbar_kws={'label': 'Count'})
plt.title(f'Confusion Matrix - Test Set\nOverall Accuracy: {overall_acc*100:.2f}%')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.tight_layout()
plt.savefig('confusion_matrix_final.png', dpi=150)
print("✅ Confusion matrix saved to: confusion_matrix_final.png")
plt.close()

# Classification report
print("\n" + "=" * 80)
print("DETAILED CLASSIFICATION REPORT")
print("=" * 80)

report = classification_report(true_labels, predicted_classes,
                               target_names=class_labels, digits=4)
print("\n" + report)

# Save metrics
metrics = {
    'overall_accuracy': float(overall_acc),
    'per_class_accuracy': {cls: float(acc) for cls, acc in per_class_acc.items()},
    'test_samples': len(true_labels),
    'test_samples_per_class': {class_labels[i]: int(np.sum(true_labels == i)) 
                               for i in range(len(class_labels))},
    'timestamp': str(np.datetime64('now'))
}

with open('model_validation_report.json', 'w') as f:
    json.dump(metrics, f, indent=2)

print("\n✅ Validation report saved to: model_validation_report.json")

# Final verdict
print("\n" + "=" * 80)
print("FINAL VERDICT")
print("=" * 80)

if overall_acc >= 0.95:
    print("\n🎉 EXCELLENT! Model achieved 95%+ accuracy!")
    print("   Ready for production deployment ✅")
elif overall_acc >= 0.90:
    print("\n🎊 TARGET ACHIEVED! Model achieved 90%+ accuracy!")
    print("   Model meets all requirements ✅")
elif overall_acc >= 0.85:
    print("\n✅ GOOD RESULT! Model achieved 85%+ accuracy.")
    print("   Consider further optimization for 90%+")
else:
    print(f"\n⚠️  Current accuracy: {overall_acc*100:.2f}%")
    print("   Consider: larger model, more data, or longer training")

print("\n" + "=" * 80 + "\n")

# Check per-class balance
min_acc = min(per_class_acc.values())
max_acc = max(per_class_acc.values())
balance = max_acc - min_acc

if balance < 0.05:
    print("✅ Per-class accuracy is well-balanced")
else:
    print(f"⚠️  Per-class accuracy variation: {balance*100:.2f}%")
    print("   (Some classes may need more attention)")

print("\n" + "=" * 80)
print("Ready to deploy! Update your app.py and restart Flask.")
print("=" * 80 + "\n")
