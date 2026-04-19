# 🏥 Breast Cancer Detection System

**A production-ready AI-powered medical image analysis system for breast cancer classification**

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/)
[![TensorFlow 2.21](https://img.shields.io/badge/tensorflow-2.21-orange.svg)](https://www.tensorflow.org/)
[![Flask 2.3](https://img.shields.io/badge/flask-2.3-lightgrey.svg)](https://flask.palletsprojects.com/)

## Overview

This system uses deep learning (DenseNet121) to classify breast cancer mammogram images into three categories:
- **Benign** (non-cancerous)
- **Malignant** (cancerous)
- **Normal** (healthy)

### Key Metrics
- **Overall Accuracy**: 81.99%
- **Benign Detection**: 80.95%
- **Malignant Detection**: 73.91%
- **Normal Detection**: 93.10%

## ✨ Features

- 🎯 **High Accuracy Classification** - 81.99% overall accuracy on test set
- 🔍 **Medical Image Validation** - Validates input images are medical images
- 🎨 **Modern Web Interface** - Responsive, user-friendly interface
- 📊 **Detailed Analysis Reports** - Complete prediction breakdown and recommendations
- 💾 **Report Export** - Download analysis as PDF/text
- 🔒 **Secure Processing** - File validation and safe image handling
- ⚡ **Fast Inference** - Real-time predictions
- 📱 **Mobile Responsive** - Works on desktop and mobile browsers
- 🐳 **Docker Ready** - Container deployment support

## 📁 Project Structure

```
.
├── app.py                      # Flask application (main entry point)
├── config_production.py         # Production configuration
├── requirements.txt             # Python dependencies
├── DEPLOYMENT.md                # Deployment guide
├── start.bat / start.sh         # Startup scripts
│
├── models/                      # Production models (REQUIRED)
│   ├── breast_cancer_model.h5
│   └── medical_validator_checkpoint.h5
│
├── static/                      # Frontend assets
│   ├── style.css
│   └── script.js
│
├── templates/                   # HTML templates
│   ├── index.html
│   └── report.html
│
├── uploads/                     # User uploaded images
├── docs/                        # Documentation
├── scripts/                     # Development/training scripts
└── archive_old/                 # Old files (not needed)
```

## 🚀 Quick Start

### Prerequisites
- Python 3.8 or higher
- pip or conda
- 8GB RAM (minimum)
- Models directory with model files (included)

### Installation (Windows)

```bash
# Clone/extract project
cd path/to/breast-cancer-detection

# Run startup script
start.bat
```

### Installation (Linux/Mac)

```bash
# Clone/extract project
cd path/to/breast-cancer-detection

# Run startup script
chmod +x start.sh
./start.sh
```

### Manual Setup

```bash
# 1. Create virtual environment
python -m venv venv

# 2. Activate (Windows)
venv\Scripts\activate
# OR Activate (Linux/Mac)
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run application
python app.py
```

Visit **http://localhost:5000** in your browser.

## 📖 Usage

### Web Interface
1. Open http://localhost:5000
2. Drag & drop or click to upload a mammogram image
3. (Optional) Add patient information
4. Click "Analyze Image"
5. Review results and confidence scores
6. Click "View in Detail" for comprehensive report

### API Usage

**Health Check:**
```bash
curl http://localhost:5000/api/health
```

**Prediction:**
```bash
curl -X POST -F "file=@mammogram.jpg" http://localhost:5000/api/predict
```

**Response:**
```json
{
  "success": true,
  "prediction": "benign",
  "confidence": 95.5,
  "all_predictions": {
    "benign": 95.5,
    "malignant": 3.2,
    "normal": 1.3
  },
  "filename": "mammogram.jpg"
}
```

## 🐳 Docker Deployment

```bash
# Build image
docker build -t breast-cancer-detection:latest .

# Run container
docker-compose up -d

# Access at http://localhost:5000
```

## 🌐 Production Deployment

### Using Gunicorn (Recommended)

```bash
pip install gunicorn

# Run with 4 workers
gunicorn -w 4 -b 0.0.0.0:5000 app:app
```

### Using Nginx Reverse Proxy

See `DEPLOYMENT.md` for complete Nginx configuration.

## 📋 Configuration

### Environment Variables

Create `.env` file:
```bash
FLASK_ENV=production
SECRET_KEY=your-secret-key
VALIDATION_THRESHOLD=0.6
```

Or copy from template:
```bash
cp .env.example .env
```

See `config_production.py` for all configuration options.

## 🔧 Troubleshooting

### Models Not Found
Ensure models are in `/models` directory:
- `models/breast_cancer_model.h5`
- `models/medical_validator_checkpoint.h5`

### Port Already in Use
```bash
python app.py --port 8000
```

### Memory Issues
- Reduce file upload size limit
- Use Gunicorn with fewer workers
- Increase server RAM

## 📚 Documentation

- **[DEPLOYMENT.md](DEPLOYMENT.md)** - Complete deployment guide
- **[docs/](docs/)** - Additional documentation
  - TRAINING_SUMMARY.md
  - ARCHITECTURE.txt
  - SETUP_GUIDE.md

## 🧪 Development

Training and development scripts available in `/scripts`:
- Model training scripts
- Testing utilities
- Data processing tools

## ⚠️ Medical Disclaimer

**IMPORTANT**: This tool is an AI-assisted diagnostic aid only. 

❌ **DO NOT** use as a substitute for professional medical evaluation  
✅ **All results must** be reviewed by qualified medical professionals  
✅ **Use in conjunction** with clinical examination and other tests  

Results are intended for medical professionals only.

## 🔒 Security Notes

Production deployment should include:
- [ ] Change `SECRET_KEY` in configuration
- [ ] Enable HTTPS/SSL
- [ ] Set `DEBUG = False`
- [ ] Configure CORS origins
- [ ] Implement rate limiting
- [ ] Add authentication
- [ ] Monitor logs
- [ ] Set up backups

See `DEPLOYMENT.md` for security checklist.

## 📊 Model Information

**Classification Model:**
- Architecture: DenseNet121 Transfer Learning
- Input: 160×160 RGB images
- Output: 3 classes (benign, malignant, normal)
- Framework: TensorFlow/Keras

**Validation Model:**
- Architecture: Binary classifier
- Purpose: Verify medical image format
- Confidence Threshold: 60%

## 🤝 Contributing

Development workflow:
1. Changes to `/scripts` and `/docs`
2. Test thoroughly
3. Update documentation
4. Do not modify production files without testing

## 📄 License

[Add your license]

## 📞 Support

For issues or questions:
- Check `DEPLOYMENT.md` troubleshooting section
- Review logs in application output
- Consult documentation in `/docs`

---

**Version**: 1.0.0  
**Last Updated**: April 2026  
**Status**: Production Ready ✅

Made with ❤️ for healthcare
