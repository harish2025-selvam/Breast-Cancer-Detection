# 🔧 Complete Setup Guide - Windows

This guide will walk you through setting up the Breast Cancer Detection System from scratch on Windows.

## ✅ Prerequisites

Before starting, ensure you have:
- Windows 10/11
- Internet connection
- At least 4GB RAM
- 2GB free disk space (for dependencies)

---

## 📥 Step 1: Install Python

1. **Download Python 3.9+** from https://www.python.org/downloads/
   - Click the large yellow "Download Python" button
   - Select the latest Python 3.11 or 3.10 version

2. **Run the installer**
   - Open the downloaded `.exe` file
   - ✅ **IMPORTANT**: Check the box **"Add Python to PATH"** at the bottom
   - Click "Install Now"

3. **Verify installation**
   - Open Command Prompt (Win + R, type `cmd`, press Enter)
   - Type: `python --version`
   - You should see something like: `Python 3.11.0`

---

## 📂 Step 2: Prepare Your Project

1. **Navigate to your project folder**
   ```
   cd d:\STUDYS\Dhanush
   ```
   Or your actual project path

2. **Verify files exist**
   - `breast_cancer_model.h5` (the AI model)
   - `detector.ipynb` (notebook)
   - `app.py` (backend)
   - `requirements.txt` (dependencies list)

---

## 🚀 Step 3: Quick Start (Easiest Method)

### Option A: Run the Setup Script (Recommended)

1. **Open Command Prompt** as Administrator:
   - Press `Win + R`
   - Type `cmd`
   - Press Ctrl + Shift + Enter (for admin)

2. **Navigate to project**
   ```
   cd d:\STUDYS\Dhanush
   ```

3. **Run the setup script**
   ```
   run.bat
   ```

This script will:
- ✅ Create a virtual environment
- ✅ Install all dependencies
- ✅ Start the server
- ✅ Open your browser automatically

**The application will open at:** http://localhost:5000

---

## 🛠️ Step 4: Manual Setup (If Script Doesn't Work)

### Step 4a: Create Virtual Environment

```cmd
# Navigate to project folder
cd d:\STUDYS\Dhanush

# Create virtual environment
python -m venv venv

# Activate it
venv\Scripts\activate

# You should see (venv) at the start of your command line
```

### Step 4b: Install Dependencies

```cmd
# This will take 5-10 minutes
pip install -r requirements.txt
```

> **Note**: TensorFlow is large (~500MB). Make sure you have good internet.

### Step 4c: Verify Installation

```cmd
# Check if Flask is installed
pip show flask

# Check if TensorFlow is installed
pip show tensorflow
```

You should see version information for both.

### Step 4d: Run the Application

```cmd
python app.py
```

You should see output like:
```
 * Running on http://127.0.0.1:5000
 * Press CTRL+C to quit
```

---

## 🌐 Step 5: Access the Web Interface

1. **Open your browser** and go to:
   ```
   http://localhost:5000
   ```

2. **You should see the Breast Cancer Detection interface**
   - Drag & drop area for images
   - Upload button
   - Instructions

---

## 🖼️ Step 6: Test the System

1. **Find a test image**
   - Any `.jpg` or `.png` image works
   - Mammogram images work best
   - Max size: 16MB

2. **Upload and analyze**
   - Drag the image to the upload area, or
   - Click the upload area to browse
   - Click "Analyze Image"
   - Wait for results (2-5 seconds)

3. **View predictions**
   - Primary classification (Benign/Malignant/Normal)
   - Confidence percentage
   - Breakdown of all classifications

---

## 🔧 Troubleshooting

### Problem: "Python is not recognized"
**Solution:**
- Restart Command Prompt
- Check Python installation: `python --version`
- If not working, reinstall Python and ✅ check "Add Python to PATH"

### Problem: "ModuleNotFoundError: No module named 'flask'"
**Solution:**
```cmd
# Make sure virtual environment is activated (you should see (venv))
venv\Scripts\activate

# Reinstall requirements
pip install -r requirements.txt
```

### Problem: "Model not loaded" in browser
**Solution:**
- Check that `breast_cancer_model.h5` exists in the project folder
- File size should be ~100MB
- If missing, re-extract or copy it from backup

### Problem: Port 5000 already in use
**Solution - Option 1:**
```cmd
# Kill the process using port 5000
netstat -ano | findstr :5000
# Find the PID and kill it
taskkill /PID <PID> /F
```

**Solution - Option 2:**
- Edit `app.py`, find this line:
  ```python
  app.run(debug=True, host='0.0.0.0', port=5000)
  ```
- Change `5000` to `8000` or another free port
- Run again: `python app.py`
- Open browser: `http://localhost:8000`

### Problem: Slow first request
**Solution:**
- This is normal! First request loads the model (~30 seconds)
- Subsequent requests are faster (2-5 seconds)
- This is expected behavior

### Problem: Out of memory error
**Solution:**
- Close other applications
- Restart your computer
- Ensure you have at least 4GB RAM available
- Check Task Manager: `Ctrl + Shift + Esc`

---

## 📋 System Requirements Verification

Run this to check your system:

```cmd
python -c "import tensorflow as tf; print(f'TensorFlow: {tf.__version__}'); import flask; print(f'Flask: {flask.__version__}')"
```

Should output something like:
```
TensorFlow: 2.13.0
Flask: 2.3.3
```

---

## 🚫 Stopping the Application

1. **In Command Prompt**: Press `Ctrl + C`
2. **Deactivate virtual environment**: Type `deactivate`
3. **Close Command Prompt**: Type `exit`

---

## 🔄 Running Again Later

To run the application again:

```cmd
cd d:\STUDYS\Dhanush
venv\Scripts\activate
python app.py
```

Or simply run:
```cmd
run.bat
```

---

## 📦 What Gets Installed

| Package | Purpose |
|---------|---------|
| Flask | Web server framework |
| TensorFlow | Deep learning framework |
| Pillow | Image processing |
| numpy | Numerical computing |
| Flask-CORS | Cross-origin requests |

**Total size**: ~800MB

---

## ⚡ Performance Tips

1. **First load (30s)**: Model initialization
2. **Subsequent loads (2-5s)**: Prediction only
3. **Multiple predictions**: Keep server running
4. **Close unused apps**: Frees up RAM for the model

---

## 🔐 Keeping Your System Secure

- ✅ Never share the `venv` folder online
- ✅ Model file stays on your computer
- ✅ Uploaded images are automatically deleted
- ✅ No data is sent to external servers
- ✅ All processing is local

---

## 🚀 Next Steps

### For Development:
- Edit `app.py` to customize the backend
- Edit `templates/index.html` for the interface
- Modify `static/style.css` for styling

### For Deployment:
- Use `docker-compose.yml` for Docker deployment
- Update port settings for production
- Configure security settings
- Set `debug=False` in `app.py`

### To Improve Model:
- Use `detector.ipynb` to retrain with new data
- Replace `breast_cancer_model.h5` with new model
- Test with same input size (160×160)

---

## 📞 Getting Help

1. **Check console output** for detailed error messages
2. **Read the README.md** for API documentation
3. **Verify file integrity** of the model file
4. **Check internet connection** for first-time TensorFlow download

---

## ✨ Success Checklist

- [x] Python installed (with PATH added)
- [x] Project files extracted
- [x] `breast_cancer_model.h5` exists
- [x] Virtual environment created
- [x] Dependencies installed
- [x] Server running at http://localhost:5000
- [x] Web interface loads
- [x] Can upload and analyze images

If all items are checked, **you're ready to go!** 🎉

---

**Need help?** Re-read the Troubleshooting section above, or check the main README.md file.

**Happy analyzing!** 🏥
