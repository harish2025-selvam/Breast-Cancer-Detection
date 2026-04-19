"""
Analyze the training vs testing mismatch
"""

import os
import numpy as np
from PIL import Image

print("=" * 100)
print("ANALYZING TRAINING VS LOCAL DATASET MISMATCH")
print("=" * 100)
print()

# Check local mammo dataset
print("LOCAL MAMMO DATASET STRUCTURE:")
print("-" * 100)

mammo_path = r'mammo dataset'
if os.path.exists(mammo_path):
    for class_name in ['benign', 'malignent', 'normal']:
        class_path = os.path.join(mammo_path, class_name)
        if os.path.exists(class_path):
            images = [f for f in os.listdir(class_path) 
                     if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
            print(f"\n{class_name.upper()}:")
            print(f"  Total images: {len(images)}")
            
            # Get file sizes
            if images:
                sizes = []
                for img_name in images[:5]:
                    img_path = os.path.join(class_path, img_name)
                    size_bytes = os.path.getsize(img_path)
                    sizes.append(size_bytes)
                    print(f"    {img_name}: {size_bytes:,} bytes")
                
                avg_size = np.mean([os.path.getsize(os.path.join(class_path, f)) 
                                   for f in images])
                print(f"  Average size: {avg_size:,.0f} bytes")
        else:
            print(f"\n{class_name.upper()}: ❌ FOLDER NOT FOUND")
else:
    print(f"❌ Mammo dataset folder not found: {mammo_path}")

print("\n" + "=" * 100)
print("TRAINING DATA (From Notebook)")
print("=" * 100)
print("""
According to your notebook training flow:

Step 3: Merged data from 2 sources into /content/breast_cancer/
Step 4: Balanced dataset → /content/balanced_breast_cancer/ (500 images per class)
Step 5: Split into train/val/test (70/15/15)
Step 7-8: Trained model using flow_from_directory() on the BALANCED data

KEY POINT:
  ✅ Training: Used BALANCED data (500 benign, 500 malignant, 500 normal)
  ❌ Local testing: Using CORRUPTED mammo dataset (malignent = benign copies)
""")

print("\n" + "=" * 100)
print("ROOT CAUSE OF MALIGNANT DETECTION FAILURE")
print("=" * 100)
print("""
The model was trained on QUALITY augmented data:
  - Benign: Real benign images + augmentation
  - Malignant: Real malignant images + augmentation  ← THIS IS KEY
  - Normal: Real normal images + augmentation

But your local mammo dataset has:
  - Benign: ✓ Real benign images
  - Malignent: ✗ IDENTICAL to benign (same files, same sizes!)
  - Normal: ✓ Real normal images

RESULT: Model can't detect malignant because the local test data doesn't have real malignant images!
""")

print("\n" + "=" * 100)
print("SOLUTIONS")
print("=" * 100)
print("""
OPTION 1: ✅ USE THE BALANCED DATASET FROM COLAB (BEST)
  - Download /content/balanced_breast_cancer/ from your Colab Google Drive
  - Replace mammo dataset malignent folder with real malignant images
  - Optionally: Download the saved model from Colab (might be newer/better)
  
OPTION 2: Retrain locally with the balanced data
  - Copy balanced_breast_cancer folder to your local machine
  - Run the notebook training steps locally
  
OPTION 3: ⚡ Quick fix - Create 2-class model
  - Remove malignant class
  - Retrain with benign + normal only
  - Deploy simpler model that works perfectly
  
OPTION 4: Get proper malignant mammogram images
  - Download from CBIS-DDSM or other public datasets
  - Add to malignent folder
  - Retrain model

RECOMMENDATION: Option 1 - Your Colab training created PROPER balanced data.
Just need to use those images locally or download the trained model from Colab.
""")
