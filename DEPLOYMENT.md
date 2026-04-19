# 🏥 Breast Cancer Detection System - Production Deployment Guide

## Overview
This is a production-ready AI-powered medical image analysis system for classifying breast cancer images. The system uses a pre-trained DenseNet121 model for classification and includes a medical image validator to ensure only valid medical images are processed.

## Project Structure

```
.
├── app.py                      # Main Flask application
├── config_production.py         # Production configuration
├── requirements.txt             # Python dependencies
├── Dockerfile                   # Docker configuration
├── docker-compose.yml           # Docker Compose configuration
│
├── models/                      # Production models (REQUIRED)
│   ├── breast_cancer_model.h5   # Main classification model (30.2 MB)
│   └── medical_validator_checkpoint.h5  # Validation model (32.6 MB)
│
├── static/                      # Frontend assets
│   ├── style.css               # Styling
│   └── script.js               # Client-side logic
│
├── templates/                   # HTML templates
│   ├── index.html              # Main interface
│   └── report.html             # Detailed report page
│
├── uploads/                     # User uploaded images (auto-created)
│
├── scripts/                     # Development/training scripts (not needed for production)
├── docs/                        # Documentation files
├── archive_old/                 # Old files and models (not needed for production)
│
└── venv/                        # Python virtual environment
```

## Prerequisites

- Python 3.8+
- pip or conda
- 8GB RAM (minimum)
- 100MB disk space for models

## Installation & Setup

### 1. Clone/Download the Project
```bash
cd /path/to/breast-cancer-detection
```

### 2. Create Virtual Environment
```bash
# Using venv
python -m venv venv

# Windows
venv\Scripts\activate

# Linux/Mac
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Verify Models are Present
```bash
# Check that these files exist:
# - models/breast_cancer_model.h5 (30.2 MB)
# - models/medical_validator_checkpoint.h5 (32.6 MB)

ls -lh models/
```

### 5. Run Development Server
```bash
python app.py
```

Visit `http://localhost:5000` in your browser.

## Production Deployment

### Using Docker

#### Build Image
```bash
docker build -t breast-cancer-detection:latest .
```

#### Run Container
```bash
docker run -p 5000:5000 \
  -v $(pwd)/uploads:/app/uploads \
  -e FLASK_ENV=production \
  breast-cancer-detection:latest
```

#### Using Docker Compose
```bash
docker-compose up -d
```

### Using Gunicorn (Recommended)

```bash
pip install gunicorn

# Run with 4 workers
gunicorn -w 4 -b 0.0.0.0:5000 app:app
```

### Using Nginx Reverse Proxy

```nginx
server {
    listen 80;
    server_name your-domain.com;

    location / {
        proxy_pass http://127.0.0.1:5000;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
    }

    location /uploads {
        alias /path/to/uploads;
    }
}
```

## API Endpoints

### Health Check
```
GET /api/health
```

### Predict
```
POST /api/predict
Content-Type: multipart/form-data

Body:
  - file: <image_file>
```

**Response (Success):**
```json
{
  "success": true,
  "prediction": "benign|malignant|normal",
  "confidence": 95.5,
  "all_predictions": {
    "benign": 95.5,
    "malignant": 3.2,
    "normal": 1.3
  },
  "filename": "image.jpg"
}
```

**Response (Validation Failed):**
```json
{
  "success": false,
  "error": "INVALID_IMAGE",
  "message": "Invalid image - Not recognized as a medical image",
  "status": 400
}
```

### Get Info
```
GET /api/info
```

## Configuration

### Environment Variables

Create a `.env` file:

```bash
# Copy from .env.example
cp .env.example .env

# Edit .env with your settings
FLASK_ENV=production
SECRET_KEY=your-secret-key-here
```

### Production Settings (config_production.py)

- `VALIDATION_THRESHOLD`: Medical image confidence threshold (default: 0.6)
- `MIN_STD_DEV`: Minimum image contrast check (default: 0.05)
- `MAX_CONTENT_LENGTH`: Max upload file size (default: 16MB)
- `CORS_ORIGINS`: Allowed CORS origins

## Model Information

### Classification Model
- **Type**: DenseNet121 Transfer Learning
- **Input Size**: 160×160 RGB pixels
- **Classes**: 3 (benign, malignant, normal)
- **Accuracy**: 81.99% (test set)
  - Benign Detection: 80.95%
  - Malignant Detection: 73.91%
  - Normal Detection: 93.10%

### Validation Model
- **Type**: Binary classifier
- **Purpose**: Validates if uploaded image is a medical mammogram/ultrasound
- **Confidence Threshold**: 60%
- **Fallback**: Standard deviation check for image contrast

## Testing

### Test API Locally
```bash
# Test health check
curl http://localhost:5000/api/health

# Test prediction with image
curl -X POST -F "file=@test_image.jpg" http://localhost:5000/api/predict
```

### Test Web Interface
Open `http://localhost:5000` and use the upload interface.

## Troubleshooting

### Issue: Model not found
**Solution**: Ensure models are in `models/` directory:
```bash
models/
├── breast_cancer_model.h5
└── medical_validator_checkpoint.h5
```

### Issue: Port 5000 already in use
**Solution**: Change port in app.py or use environment variable:
```bash
python app.py --port 8000
```

### Issue: Out of memory
**Solution**: 
- Reduce batch size in preprocessing
- Use Gunicorn with fewer workers
- Increase server RAM

### Issue: Medical validator not loaded
**Solution**: The system will still work but without image validation. To enable:
1. Ensure model file exists in `models/`
2. Restart the application

## Production Checklist

- [ ] Models are in `models/` directory
- [ ] `requirements.txt` is up to date
- [ ] `SECRET_KEY` is set in environment
- [ ] CORS origins are configured
- [ ] Upload directory has proper permissions
- [ ] Logs are being captured
- [ ] Monitoring is set up
- [ ] Backups are configured

## Deployment Variants

### Minimal Deployment
Just Flask (for testing):
```bash
python app.py
```

### Standard Deployment
Flask with Gunicorn + Nginx:
```bash
gunicorn -w 4 -b 0.0.0.0:5000 app:app
```

### Container Deployment
Docker container:
```bash
docker-compose up -d
```

## Security Notes

⚠️ **Important for Production:**
1. Set `DEBUG = False`
2. Change `SECRET_KEY` 
3. Use HTTPS (SSL certificate)
4. Validate and sanitize all inputs
5. Implement rate limiting
6. Add authentication/authorization
7. Use environment variables for secrets
8. Monitor error logs
9. Set up backup strategy

## Support & Documentation

- **API Documentation**: See inline comments in `app.py`
- **Model Training**: See `/docs/TRAINING_SUMMARY.md`
- **Architecture**: See `/docs/ARCHITECTURE.txt`
- **Development Scripts**: See `/scripts/`

## License

[Add your license information]

## Disclaimer

⚠️ **MEDICAL DISCLAIMER**: This tool is an AI-assisted diagnostic aid only. Results must be reviewed and confirmed by qualified medical professionals before any clinical decision-making. Do not use as a substitute for professional medical evaluation.

---

**Last Updated**: April 19, 2026  
**Version**: 1.0.0 Production Release
