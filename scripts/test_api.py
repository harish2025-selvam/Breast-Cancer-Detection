"""Test the /api/predict endpoint with test images"""
import requests
import json

print("Testing /api/predict endpoint with non-medical test images...")
print("=" * 60)

# Test with random noise image
print("\n1. Testing with random noise image (test_image_random.jpg):")
with open('test_image_random.jpg', 'rb') as f:
    files = {'file': f}
    response = requests.post('http://localhost:5000/api/predict', files=files)
    print(f"   Status Code: {response.status_code}")
    print(f"   Response: {json.dumps(response.json(), indent=2)}")

# Test with solid color image
print("\n2. Testing with solid color image (test_image_solid.jpg):")
with open('test_image_solid.jpg', 'rb') as f:
    files = {'file': f}
    response = requests.post('http://localhost:5000/api/predict', files=files)
    print(f"   Status Code: {response.status_code}")
    print(f"   Response: {json.dumps(response.json(), indent=2)}")

# Test with a real medical image (should pass)
print("\n3. Testing with real medical image (should pass validation):")
test_medical = 'local_train/benign/benign_00001.jpg'
with open(test_medical, 'rb') as f:
    files = {'file': f}
    response = requests.post('http://localhost:5000/api/predict', files=files)
    print(f"   Status Code: {response.status_code}")
    data = response.json()
    if response.ok:
        print(f"   ✓ Prediction: {data['prediction']}")
        print(f"   ✓ Confidence: {data['confidence']}%")
    else:
        print(f"   ✗ Error: {data.get('error', 'Unknown error')}")
        print(f"   Message: {data.get('message', 'No message')}")

print("\n" + "=" * 60)
