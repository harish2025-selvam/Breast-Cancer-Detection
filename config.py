"""
Configuration file for Breast Cancer Detection System
"""

# Flask Configuration
FLASK_CONFIG = {
    'DEBUG': True,  # Set to False for production
    'HOST': '0.0.0.0',  # Listen on all interfaces
    'PORT': 5000,  # Port number
    'THREADED': True,  # Enable threaded mode
}

# Model Configuration
MODEL_CONFIG = {
    'MODEL_PATH': 'breast_cancer_model.h5',
    'IMAGE_SIZE': (160, 160),
    'CLASS_NAMES': ['benign', 'malignant', 'normal'],
}

# Upload Configuration
UPLOAD_CONFIG = {
    'UPLOAD_FOLDER': 'uploads',
    'MAX_FILE_SIZE': 16 * 1024 * 1024,  # 16MB
    'ALLOWED_EXTENSIONS': {'png', 'jpg', 'jpeg', 'gif'},
}

# Security Configuration
SECURITY_CONFIG = {
    'ENABLE_CORS': True,
    'CORS_ORIGINS': '*',  # Change to specific domains in production
}

# Application Information
APP_INFO = {
    'APP_NAME': 'Breast Cancer Detection System',
    'VERSION': '1.0.0',
    'AUTHOR': 'Medical AI Team',
    'DESCRIPTION': 'AI-powered breast cancer detection using CNN + Transformer',
}
