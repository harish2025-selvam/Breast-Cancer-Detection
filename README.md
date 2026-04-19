# 🏥 Breast Cancer Detection System

A full-stack AI-powered web application for breast cancer detection and classification using deep learning. The system classifies mammogram images into **Benign**, **Malignant**, or **Normal** categories with high accuracy.

## 📋 Features

- **AI-Powered Analysis**: Uses a CNN + Transformer Hybrid model for image classification
- **Interactive Web Interface**: Modern, responsive frontend with drag-and-drop support
- **Real-time Predictions**: Instant results with confidence scores
- **Detailed Breakdown**: Shows confidence percentages for all classifications
- **Report Download**: Export analysis results as text reports
- **Medical-Grade Security**: File validation and secure processing
- **Cross-Platform**: Works on Windows, macOS, and Linux

## 🏗️ Project Structure

```
breast_cancer_model.h5          # Pre-trained TensorFlow model
detector.ipynb                   # Original Jupyter notebook
app.py                          # Flask backend API
requirements.txt                # Python dependencies
README.md                       # This file

templates/
├── index.html                  # Main frontend HTML

static/
├── style.css                   # Frontend styling
└── script.js                   # Frontend JavaScript

uploads/                        # Temporary image storage
```

## 🚀 Quick Start

### Prerequisites
- Python 3.8 or higher
- pip (Python package manager)
- 4GB+ RAM (for model inference)

### Installation

1. **Clone or extract the project**
   ```bash
   cd path/to/breast_cancer_model
   ```

2. **Create a virtual environment** (Recommended)
   ```bash
   python -m venv venv
   # Activate virtual environment:
   # Windows
   venv\Scripts\activate
   # macOS/Linux
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```
   
   > **Note**: TensorFlow download may take 5-10 minutes on first install

4. **Verify model file exists**
   ```bash
   ls breast_cancer_model.h5
   # or on Windows:
   dir breast_cancer_model.h5
   ```

### Running the Application

1. **Start the Flask server**
   ```bash
   python app.py
   ```

2. **Open in your browser**
   ```
   http://localhost:5000
   ```

3. **Upload an image** and get instant predictions!

## 📖 How to Use

1. **Upload an Image**
   - Click the upload area or drag & drop a mammogram image
   - Supported formats: PNG, JPG, JPEG, GIF
   - Maximum file size: 16MB

2. **View Results**
   - Primary classification (Benign/Malignant/Normal)
   - Confidence score percentage
   - Detailed breakdown of all classifications

3. **Download Report**
   - Click "Download Results" to export analysis as a text file
   - Includes timestamp, predictions, and disclaimer

## 🔧 Configuration

### Flask Settings

Edit `app.py` to customize:

```python
# Change server port (default: 5000)
app.run(port=8000)

# Change debug mode
app.run(debug=False)  # For production

# Change upload directory
UPLOAD_FOLDER = 'uploads'

# Change allowed file extensions
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif'}

# Change max file size (default: 16MB)
MAX_FILE_SIZE = 32 * 1024 * 1024  # 32MB
```

## 📊 Model Information

- **Model Type**: CNN + Transformer Hybrid
- **Input Size**: 160×160 pixels (RGB)
- **Output Classes**: 3 (Benign, Malignant, Normal)
- **Framework**: TensorFlow/Keras
- **Model File Size**: ~100MB (approx)

## 🔌 API Endpoints

### Health Check
```
GET /api/health
Response: {
  "status": "healthy",
  "model_loaded": true,
  "classes": ["benign", "malignant", "normal"]
}
```

### Predict
```
POST /api/predict
Content-Type: multipart/form-data
Body: {file: <image_file>}

Response: {
  "success": true,
  "prediction": "benign",
  "confidence": 92.45,
  "all_predictions": {
    "benign": 92.45,
    "malignant": 5.20,
    "normal": 2.35
  },
  "filename": "image.jpg"
}
```

### Info
```
GET /api/info
Response: {
  "app_name": "Breast Cancer Detection System",
  "version": "1.0.0",
  "model": "CNN + Transformer Hybrid Model",
  "classes": ["benign", "malignant", "normal"],
  "image_size": [160, 160],
  "description": "..."
}
```

## ⚠️ Important Disclaimer

**This is an AI-assisted tool designed to support medical professionals. It should NOT be used as the sole basis for clinical decision-making.**

- Always have results reviewed by qualified radiologists or medical professionals
- This tool is meant to augment, not replace, human expertise
- Results may contain errors or limitations
- Follow established medical protocols and guidelines

## 🐛 Troubleshooting

### Model Not Loading
```
Error: Model not loaded
Solution:
1. Verify breast_cancer_model.h5 exists in the project root
2. Ensure sufficient disk space and RAM
3. Try reinstalling TensorFlow: pip install --upgrade tensorflow
```

### Port Already in Use
```
Error: Address already in use
Solution:
1. Kill the process using port 5000:
   # Windows: netstat -ano | findstr :5000
   # macOS/Linux: lsof -i :5000
2. Or change the port in app.py: app.run(port=8000)
```

### Image Upload Failed
```
Error: Image preprocessing error
Solution:
1. Verify image is valid (not corrupted)
2. Try converting image to JPG format
3. Check file size is < 16MB
```

### Memory Issues
```
Error: Out of memory
Solution:
1. Close other applications
2. Increase available RAM
3. Reduce batch size if modifying code
```

## 📈 Performance Tips

- **First Request**: May take 5-10 seconds (model initialization)
- **Subsequent Requests**: 2-3 seconds for prediction
- **Optimal Performance**: Dedicated GPU recommended for production

## 🔐 Security Features

- File type validation (images only)
- File size limits (16MB max)
- Secure filename handling
- Automatic file cleanup after processing
- CORS enabled for API access

## 📦 Deployment

### For Local Network
```bash
python app.py --host=0.0.0.0 --port=5000
```

### Using Gunicorn (Production)
```bash
pip install gunicorn
gunicorn -w 4 -b 0.0.0.0:5000 app:app
```

### Using Docker
```dockerfile
FROM python:3.9
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
CMD ["python", "app.py"]
```

## 🤝 Contributing

To improve the model or frontend:

1. Modify `app.py` for backend changes
2. Edit `templates/index.html`, `static/style.css`, `static/script.js` for frontend
3. Retrain model using `detector.ipynb` with new datasets
4. Update `breast_cancer_model.h5` with new model

## 📝 License

This project is provided for educational and research purposes.

## 📞 Support

For issues or questions:
1. Check the Troubleshooting section
2. Verify all dependencies are installed correctly
3. Ensure the model file exists and is uncorrupted
4. Check console logs for detailed error messages

## 🎯 Next Steps

- Deploy to cloud (AWS, GCP, Azure)
- Add batch processing for multiple images
- Integrate with hospital management systems
- Add user authentication and logging
- Implement model explainability (LIME, SHAP)

---

**Built with ❤️ for medical image analysis**

Last Updated: 2024
Version: 1.0.0
