"""
Production Configuration for Breast Cancer Detection System
Use this configuration for production deployments
"""

import os

class ProductionConfig:
    """Production configuration settings"""
    
    # Flask Settings
    DEBUG = False
    TESTING = False
    SECRET_KEY = os.environ.get('SECRET_KEY', 'change-this-in-production')
    
    # File Upload Settings
    UPLOAD_FOLDER = 'uploads'
    MAX_CONTENT_LENGTH = 16 * 1024 * 1024  # 16MB max file size
    ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif'}
    
    # Model Paths
    MODEL_PATH = os.path.join('models', 'breast_cancer_model.h5')
    VALIDATOR_MODEL_PATHS = [
        os.path.join('models', 'medical_validator_checkpoint.h5'),
        os.path.join('models', 'medical_validator.h5'),
        os.path.join('models', 'medical_validator.keras')
    ]
    
    # Image Processing
    IMAGE_SIZE = (160, 160)
    CLASS_NAMES = ['benign', 'malignant', 'normal']
    
    # Medical Image Validation
    VALIDATION_THRESHOLD = 0.6  # Confidence threshold for medical image validation
    MIN_STD_DEV = 0.05  # Minimum standard deviation for contrast check
    
    # CORS Settings
    CORS_ORIGINS = ['*']  # Change to specific domains in production
    
    # Server Settings
    HOST = '0.0.0.0'
    PORT = 5000

class DevelopmentConfig(ProductionConfig):
    """Development configuration settings"""
    DEBUG = True
    TESTING = False

class TestingConfig(ProductionConfig):
    """Testing configuration settings"""
    TESTING = True
    DEBUG = True

# Select config based on environment
config = {
    'production': ProductionConfig,
    'development': DevelopmentConfig,
    'testing': TestingConfig,
    'default': DevelopmentConfig
}
