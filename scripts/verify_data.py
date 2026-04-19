"""
Data Verification Script
Counts images in all directories to ensure proper data organization
"""

import os
from pathlib import Path

def count_images_in_dir(directory):
    """Count all image files in directory"""
    if not os.path.exists(directory):
        return 0
    
    image_count = 0
    for ext in ['*.jpg', '*.png', '*.jpeg', '*.JPG', '*.PNG', '*.JPEG']:
        image_count += len(list(Path(directory).glob(ext)))
    
    return image_count

print("=" * 80)
print("DATA VERIFICATION REPORT")
print("=" * 80)

datasets = ['local_train', 'local_val', 'local_test']
classes = ['benign', 'malignant', 'normal']

total_images = 0

for dataset in datasets:
    print(f"\n{dataset.upper()}:")
    print("-" * 40)
    
    dataset_total = 0
    for class_name in classes:
        path = os.path.join(dataset, class_name)
        count = count_images_in_dir(path)
        dataset_total += count
        total_images += count
        print(f"  {class_name:12s}: {count:5d} images")
    
    print(f"  {'TOTAL':12s}: {dataset_total:5d} images")

print("\n" + "=" * 80)
print(f"TOTAL IMAGES: {total_images}")
print("=" * 80)

# Check if data is sufficient
if total_images < 500:
    print("⚠️  WARNING: Very low image count. Consider using data augmentation.")
elif total_images < 1000:
    print("⚠️  WARNING: Limited images. Results may vary.")
else:
    print("✅ Sufficient data for training!")
