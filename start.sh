#!/bin/bash

# Breast Cancer Detection - Linux/Mac Startup Script

echo ""
echo "========================================"
echo "Breast Cancer Detection System"
echo "========================================"
echo ""

# Check if venv exists
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
fi

# Activate virtual environment
source venv/bin/activate

# Install/check dependencies
echo "Installing/checking dependencies..."
pip install -q -r requirements.txt

# Run the application
echo ""
echo "========================================"
echo "Starting Flask Application"
echo "========================================"
echo ""
echo "Server will be available at: http://localhost:5000"
echo ""

python app.py
