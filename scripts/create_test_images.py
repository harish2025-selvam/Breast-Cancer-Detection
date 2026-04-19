"""Create a test non-medical image to verify validation works"""
from PIL import Image
import numpy as np

# Create a simple non-medical image (random noise)
random_noise = np.random.randint(0, 256, (160, 160, 3), dtype=np.uint8)
img = Image.fromarray(random_noise, 'RGB')
img.save('test_image_random.jpg')

print("✓ Created test_image_random.jpg - a random noise image (non-medical)")

# Create another non-medical image (solid color - uniform, should fail std_dev check)
solid_color = np.ones((160, 160, 3), dtype=np.uint8) * 128  # Gray
img2 = Image.fromarray(solid_color, 'RGB')
img2.save('test_image_solid.jpg')

print("✓ Created test_image_solid.jpg - a solid color image (definitely non-medical)")
