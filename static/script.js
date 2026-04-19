// ===========================
// Breast Cancer Detection Frontend
// ===========================

// DOM Elements
const uploadArea = document.getElementById('uploadArea');
const fileInput = document.getElementById('fileInput');
const fileInfo = document.getElementById('fileInfo');
const preview = document.getElementById('preview');
const fileName = document.getElementById('fileName');
const fileSize = document.getElementById('fileSize');
const clearBtn = document.getElementById('clearBtn');
const submitBtn = document.getElementById('submitBtn');
const loadingSpinner = document.getElementById('loadingSpinner');
const resultsSection = document.getElementById('resultsSection');
const predictionBox = document.getElementById('predictionBox');
const predictionResult = document.getElementById('predictionResult');
const confidenceScore = document.getElementById('confidenceScore');
const predictionBars = document.getElementById('predictionBars');
const newAnalysisBtn = document.getElementById('newAnalysisBtn');
const downloadToggle = document.getElementById('downloadToggle');
const downloadMenu = document.getElementById('downloadMenu');
const downloadTxtBtn = document.getElementById('downloadTxtBtn');
const downloadCsvBtn = document.getElementById('downloadCsvBtn');
const copyResultsBtn = document.getElementById('copyResultsBtn');
const errorBox = document.getElementById('errorBox');
const statusIndicator = document.getElementById('statusIndicator');
const darkModeToggle = document.getElementById('darkModeToggle');
const disclaimerAcceptBtn = document.getElementById('disclaimerAcceptBtn');
const medicalDisclaimer = document.querySelector('.medical-disclaimer');
const historySection = document.getElementById('historySection');
const historyList = document.getElementById('historyList');
const clearHistoryBtn = document.getElementById('clearHistoryBtn');
const patientIDInput = document.getElementById('patientID');
const patientAgeInput = document.getElementById('patientAge');
const clinicianNameInput = document.getElementById('clinicianName');
const analysisDateInput = document.getElementById('analysisDate');
const notesInput = document.getElementById('notes');
const confidenceAlert = document.getElementById('confidenceAlert');
const riskIndicator = document.getElementById('riskIndicator');

let selectedFile = null;
let lastPrediction = null;
let predictionHistory = [];

// Set today's date
const today = new Date().toISOString().split('T')[0];
if (analysisDateInput) {
    analysisDateInput.value = today;
}

// ===========================
// Initialize
// ===========================

document.addEventListener('DOMContentLoaded', () => {
    setupEventListeners();
    checkModelHealth();
});

function setupEventListeners() {
    // Upload area clicks
    uploadArea.addEventListener('click', () => fileInput.click());

    // Drag and drop
    uploadArea.addEventListener('dragover', (e) => {
        e.preventDefault();
        uploadArea.classList.add('dragover');
    });

    uploadArea.addEventListener('dragleave', () => {
        uploadArea.classList.remove('dragover');
    });

    uploadArea.addEventListener('drop', (e) => {
        e.preventDefault();
        uploadArea.classList.remove('dragover');
        if (e.dataTransfer.files.length > 0) {
            handleFileSelect(e.dataTransfer.files[0]);
        }
    });

    // File input change
    fileInput.addEventListener('change', (e) => {
        if (e.target.files.length > 0) {
            handleFileSelect(e.target.files[0]);
        }
    });

    // Clear button
    clearBtn.addEventListener('click', resetForm);

    // Submit button
    submitBtn.addEventListener('click', submitImage);

    // New analysis button
    newAnalysisBtn.addEventListener('click', resetForm);

    // Download dropdown
    downloadToggle.addEventListener('click', () => {
        downloadMenu.classList.toggle('open');
    });

    downloadTxtBtn.addEventListener('click', () => downloadResults('txt'));
    downloadCsvBtn.addEventListener('click', () => downloadResults('csv'));
    copyResultsBtn.addEventListener('click', copyResultsToClipboard);

    // Close dropdown when clicking outside
    document.addEventListener('click', (e) => {
        if (!e.target.closest('.download-dropdown')) {
            downloadMenu.classList.remove('open');
        }
    });

    // Dark mode toggle
    darkModeToggle.addEventListener('click', toggleDarkMode);

    // Disclaimer accept button
    disclaimerAcceptBtn.addEventListener('click', acceptDisclaimer);

    // Clear history button
    clearHistoryBtn.addEventListener('click', clearPredictionHistory);

    // Load saved preferences
    loadPreferences();
}

// ===========================
// File Handling
// ===========================

function handleFileSelect(file) {
    // Validate file type
    const validTypes = ['image/png', 'image/jpeg', 'image/jpg', 'image/gif'];
    if (!validTypes.includes(file.type)) {
        showError('Invalid file type. Please select a valid image (PNG, JPG, JPEG, or GIF).');
        return;
    }

    // Validate file size (max 16MB)
    if (file.size > 16 * 1024 * 1024) {
        showError('File size is too large. Maximum file size is 16MB.');
        return;
    }

    selectedFile = file;

    // Show preview
    const reader = new FileReader();
    reader.onload = (e) => {
        preview.src = e.target.result;
        fileName.textContent = file.name;
        fileSize.textContent = (file.size / 1024).toFixed(2) + ' KB';

        uploadArea.style.display = 'none';
        fileInfo.style.display = 'block';
        submitBtn.disabled = false;
        resultsSection.style.display = 'none';
    };
    reader.readAsDataURL(file);
}

function resetForm() {
    selectedFile = null;
    fileInput.value = '';
    fileInfo.style.display = 'none';
    uploadArea.style.display = 'block';
    submitBtn.disabled = true;
    resultsSection.style.display = 'none';
    loadingSpinner.style.display = 'none';
    errorBox.style.display = 'none';
}

// ===========================
// API Calls
// ===========================

async function checkModelHealth() {
    try {
        const response = await fetch('/api/health');
        const data = await response.json();

        if (data.model_loaded) {
            statusIndicator.textContent = '✓ Connected';
            statusIndicator.style.background = '#10b981';
        } else {
            statusIndicator.textContent = '✗ Model Not Loaded';
            statusIndicator.style.background = '#ef4444';
        }
    } catch (error) {
        console.error('Error checking model health:', error);
        statusIndicator.textContent = '✗ Disconnected';
        statusIndicator.style.background = '#ef4444';
    }
}

async function submitImage() {
    if (!selectedFile) {
        showError('No file selected');
        return;
    }

    // Show loading spinner
    loadingSpinner.style.display = 'block';
    resultsSection.style.display = 'none';
    errorBox.style.display = 'none';
    submitBtn.disabled = true;

    try {
        const formData = new FormData();
        formData.append('file', selectedFile);

        const response = await fetch('/api/predict', {
            method: 'POST',
            body: formData
        });

        const data = await response.json();

        console.log('API Response Status:', response.status);
        console.log('API Response OK:', response.ok);
        console.log('API Response Data:', data);

        // Handle medical image validation error (400 status code)
        if (!response.ok) {
            // This handles validation failures and other errors
            console.error('Validation or prediction failed:', data);
            
            // Check if it's a medical image validation error
            if (data.error === 'INVALID_IMAGE' || data.error === 'INVALID_IMAGE_ERROR') {
                showError(`❌ ${data.message || 'Invalid image'}`);
                console.error('Medical image validation failed:', data.message);
                return;
            }
            
            // Handle other errors
            showError(data.error || data.message || 'Prediction failed. Please try again.');
            return;
        }

        // Success - check if validation passed
        if (data.success === false) {
            showError(`❌ ${data.message || 'Invalid image'}`);
            return;
        }

        // Store prediction for download
        lastPrediction = data;

        // Display results
        displayResults(data);

    } catch (error) {
        console.error('Fetch Error:', error);
        showError('Network error. Please try again.');
    } finally {
        loadingSpinner.style.display = 'none';
        submitBtn.disabled = false;
    }
}

// ===========================
// Display Results
// ===========================

function displayResults(data) {
    // Update prediction result
    predictionResult.textContent = data.prediction.toUpperCase();
    confidenceScore.textContent = `Confidence: ${data.confidence}%`;

    // Show confidence alert and risk indicator
    showConfidenceAlert(data.confidence, data.prediction);
    showRiskIndicator(data.prediction);

    // Set color based on prediction
    const predictionColors = {
        'benign': 'linear-gradient(135deg, #10b981 0%, #059669 100%)',
        'malignant': 'linear-gradient(135deg, #ef4444 0%, #dc2626 100%)',
        'normal': 'linear-gradient(135deg, #3b82f6 0%, #2563eb 100%)'
    };

    predictionBox.style.background = predictionColors[data.prediction] || predictionColors['normal'];

    // Display all predictions
    displayPredictionBars(data.all_predictions);

    // Add to history
    addToHistory(data);

    // Clear patient form after successful analysis
    clearPatientForm();

    // Show results section
    resultsSection.style.display = 'block';
    window.scrollTo({ top: resultsSection.offsetTop - 100, behavior: 'smooth' });
}

function displayPredictionBars(predictions) {
    predictionBars.innerHTML = '';

    const sortedPredictions = Object.entries(predictions).sort((a, b) => b[1] - a[1]);

    sortedPredictions.forEach(([className, percentage]) => {
        const item = document.createElement('div');
        item.className = 'prediction-item';

        const label = document.createElement('div');
        label.className = 'prediction-label-text';
        label.textContent = className;

        const barContainer = document.createElement('div');
        barContainer.className = 'prediction-bar-container';

        const bar = document.createElement('div');
        bar.className = `prediction-bar ${className}`;
        bar.style.width = percentage + '%';

        const percentageText = document.createElement('span');
        percentageText.className = 'prediction-percentage';
        percentageText.textContent = percentage.toFixed(2) + '%';

        bar.appendChild(percentageText);
        barContainer.appendChild(bar);

        item.appendChild(label);
        item.appendChild(barContainer);

        predictionBars.appendChild(item);
    });
}

function showConfidenceAlert(confidence, prediction) {
    confidenceAlert.style.display = 'block';
    
    if (confidence < 70) {
        confidenceAlert.className = 'confidence-alert danger';
        confidenceAlert.innerHTML = `
            ⚠️ <strong>Low Confidence Alert:</strong> The model's confidence is ${confidence}%. 
            This prediction should be carefully reviewed by medical professionals.
        `;
    } else if (confidence < 85) {
        confidenceAlert.className = 'confidence-alert warning';
        confidenceAlert.innerHTML = `
            ℹ️ <strong>Moderate Confidence:</strong> The model's confidence is ${confidence}%. 
            Additional medical evaluation is recommended.
        `;
    } else {
        confidenceAlert.style.display = 'none';
    }
}

function showRiskIndicator(prediction) {
    riskIndicator.style.display = 'block';
    
    if (prediction === 'malignant') {
        riskIndicator.className = 'risk-indicator high';
        riskIndicator.innerHTML = `
            🔴 <strong>HIGH RISK:</strong> This image has been classified as MALIGNANT. 
            Immediate consultation with medical professionals is strongly recommended.
        `;
    } else if (prediction === 'benign') {
        riskIndicator.className = 'risk-indicator low';
        riskIndicator.innerHTML = `
            🟢 <strong>LOW RISK:</strong> This image has been classified as BENIGN. 
            Continue with regular monitoring as recommended by your physician.
        `;
    } else {
        riskIndicator.className = 'risk-indicator low';
        riskIndicator.innerHTML = `
            🟢 <strong>NORMAL:</strong> This image has been classified as NORMAL. 
            No abnormalities detected.
        `;
    }
}

// ===========================
// Utility Functions
// ===========================

function showError(message) {
    errorBox.innerHTML = `<strong>❌ Error:</strong> ${message}`;
    errorBox.style.display = 'block';
    errorBox.style.backgroundColor = '#fee';
    errorBox.style.borderColor = '#f88';
    errorBox.style.color = '#c00';
    loadingSpinner.style.display = 'none';
    resultsSection.style.display = 'none';
    window.scrollTo({ top: errorBox.offsetTop - 50, behavior: 'smooth' });
}

function downloadResults(format = 'txt') {
    if (!lastPrediction) {
        showError('No prediction results to download');
        return;
    }

    const timestamp = new Date().toLocaleString();
    const patientInfo = {
        id: patientIDInput.value || 'N/A',
        age: patientAgeInput.value || 'N/A',
        clinician: clinicianNameInput.value || 'N/A',
        date: analysisDateInput.value || 'N/A',
        notes: notesInput.value || 'N/A'
    };

    if (format === 'txt') {
        downloadAsTxt(timestamp, patientInfo);
    } else if (format === 'csv') {
        downloadAsCsv(timestamp, patientInfo);
    }
    
    downloadMenu.classList.remove('open');
}

function downloadAsTxt(timestamp, patientInfo) {
    const results = `
BREAST CANCER DETECTION ANALYSIS REPORT
========================================

ANALYSIS INFORMATION
-------------------
Timestamp: ${timestamp}
File: ${lastPrediction.filename}

PATIENT INFORMATION
------------------
Patient ID/MRN: ${patientInfo.id}
Age: ${patientInfo.age}
Analysis Date: ${patientInfo.date}

CLINICIAN INFORMATION
--------------------
Clinician Name: ${patientInfo.clinician}

PRIMARY PREDICTION
------------------
Classification: ${lastPrediction.prediction.toUpperCase()}
Confidence: ${lastPrediction.confidence}%

DETAILED BREAKDOWN
------------------
${Object.entries(lastPrediction.all_predictions)
    .map(([className, confidence]) => `${className.charAt(0).toUpperCase() + className.slice(1)}: ${confidence}%`)
    .join('\n')}

CLINICAL NOTES
--------------
${patientInfo.notes}

DISCLAIMER
----------
This is an AI-assisted tool designed to support medical professionals.
Results should always be reviewed and confirmed by qualified healthcare providers.
Do not rely solely on this analysis for clinical decision-making.

Model Performance (Test Set):
- Overall Accuracy: 81.99%
- Benign Detection: 80.95%
- Malignant Detection: 73.91%
- Normal Detection: 93.10%

========================================
Generated by Breast Cancer Detection System v1.0.0
    `.trim();

    const element = document.createElement('a');
    element.setAttribute('href', 'data:text/plain;charset=utf-8,' + encodeURIComponent(results));
    element.setAttribute('download', `breast_cancer_report_${Date.now()}.txt`);
    element.style.display = 'none';
    document.body.appendChild(element);
    element.click();
    document.body.removeChild(element);
}

function downloadAsCsv(timestamp, patientInfo) {
    const rows = [
        ['Breast Cancer Detection - Analysis Report'],
        [],
        ['Analysis Information'],
        ['Timestamp', timestamp],
        ['Filename', lastPrediction.filename],
        [],
        ['Patient Information'],
        ['Patient ID/MRN', patientInfo.id],
        ['Age', patientInfo.age],
        ['Analysis Date', patientInfo.date],
        [],
        ['Clinician Information'],
        ['Clinician Name', patientInfo.clinician],
        [],
        ['Prediction Results'],
        ['Classification', lastPrediction.prediction.toUpperCase()],
        ['Confidence', `${lastPrediction.confidence}%`],
        [],
        ['Detailed Breakdown'],
        ['Class', 'Confidence']
    ];

    Object.entries(lastPrediction.all_predictions).forEach(([className, confidence]) => {
        rows.push([className, `${confidence}%`]);
    });

    rows.push([]);
    rows.push(['Clinical Notes', patientInfo.notes]);
    rows.push([]);
    rows.push(['Model Performance (Test Set)']);
    rows.push(['Metric', 'Accuracy']);
    rows.push(['Overall Accuracy', '81.99%']);
    rows.push(['Benign Detection', '80.95%']);
    rows.push(['Malignant Detection', '73.91%']);
    rows.push(['Normal Detection', '93.10%']);

    const csv = rows.map(row => row.map(cell => `"${cell}"`).join(',')).join('\n');
    const element = document.createElement('a');
    element.setAttribute('href', 'data:text/csv;charset=utf-8,' + encodeURIComponent(csv));
    element.setAttribute('download', `breast_cancer_report_${Date.now()}.csv`);
    element.style.display = 'none';
    document.body.appendChild(element);
    element.click();
    document.body.removeChild(element);
}

function copyResultsToClipboard() {
    if (!lastPrediction) {
        showError('No prediction results to copy');
        return;
    }

    const timestamp = new Date().toLocaleString();
    const results = `
BREAST CANCER DETECTION ANALYSIS
================================
Timestamp: ${timestamp}
File: ${lastPrediction.filename}

Classification: ${lastPrediction.prediction.toUpperCase()}
Confidence: ${lastPrediction.confidence}%

Detailed Breakdown:
${Object.entries(lastPrediction.all_predictions)
    .map(([className, confidence]) => `  ${className}: ${confidence}%`)
    .join('\n')}

Note: This is an AI-assisted tool. Results must be reviewed by medical professionals.
    `.trim();

    navigator.clipboard.writeText(results).then(() => {
        // Show success message
        const originalText = copyResultsBtn.textContent;
        copyResultsBtn.textContent = '✅ Copied!';
        setTimeout(() => {
            copyResultsBtn.textContent = originalText;
        }, 2000);
    }).catch(err => {
        showError('Failed to copy to clipboard');
    });

    downloadMenu.classList.remove('open');
}

// ===========================
// Preferences & Persistence
// ===========================

function toggleDarkMode() {
    document.body.classList.toggle('dark-mode');
    localStorage.setItem('darkMode', document.body.classList.contains('dark-mode'));
}

function loadPreferences() {
    const darkMode = localStorage.getItem('darkMode') === 'true';
    if (darkMode) {
        document.body.classList.add('dark-mode');
    }

    // Load prediction history
    const savedHistory = localStorage.getItem('predictionHistory');
    if (savedHistory) {
        predictionHistory = JSON.parse(savedHistory);
        updateHistoryDisplay();
    }

    // Load disclaimer acceptance
    const disclaimerAccepted = localStorage.getItem('disclaimerAccepted') === 'true';
    if (disclaimerAccepted) {
        medicalDisclaimer.classList.add('accepted');
    }
}

function acceptDisclaimer() {
    localStorage.setItem('disclaimerAccepted', 'true');
    medicalDisclaimer.classList.add('accepted');
}

// ===========================
// Prediction History
// ===========================

function addToHistory(prediction) {
    const historyEntry = {
        id: Date.now(),
        prediction: prediction.prediction,
        confidence: prediction.confidence,
        filename: prediction.filename,
        timestamp: new Date().toLocaleString(),
        patientID: patientIDInput.value || 'N/A',
        patientAge: patientAgeInput.value || 'N/A',
        clinicianName: clinicianNameInput.value || 'N/A',
        analysisDate: analysisDateInput.value || 'N/A',
        notes: notesInput.value || '',
        allPredictions: prediction.all_predictions
    };

    predictionHistory.unshift(historyEntry);
    
    // Keep only last 20 predictions
    if (predictionHistory.length > 20) {
        predictionHistory.pop();
    }

    localStorage.setItem('predictionHistory', JSON.stringify(predictionHistory));
    updateHistoryDisplay();
}

function updateHistoryDisplay() {
    if (predictionHistory.length === 0) {
        historyList.innerHTML = '<p class="empty-history">No analysis history yet</p>';
        return;
    }

    historyList.innerHTML = '';
    predictionHistory.forEach((item, index) => {
        const historyItem = document.createElement('div');
        historyItem.className = 'history-item';
        
        const predictionColor = {
            'benign': '#10b981',
            'malignant': '#ef4444',
            'normal': '#3b82f6'
        }[item.prediction];

        // Build patient details section
        let patientDetailsHTML = '';
        if (item.patientID !== 'N/A' || item.patientAge !== 'N/A' || item.clinicianName !== 'N/A') {
            patientDetailsHTML = '<div class="history-patient-details" style="margin-top: 8px; padding-top: 8px; border-top: 1px solid var(--border-color);">';
            
            if (item.patientID !== 'N/A') {
                patientDetailsHTML += `<div style="font-size: 0.8em; color: var(--text-secondary);">Patient ID: <strong>${item.patientID}</strong></div>`;
            }
            if (item.patientAge !== 'N/A') {
                patientDetailsHTML += `<div style="font-size: 0.8em; color: var(--text-secondary);">Age: <strong>${item.patientAge}</strong></div>`;
            }
            if (item.clinicianName !== 'N/A') {
                patientDetailsHTML += `<div style="font-size: 0.8em; color: var(--text-secondary);">Clinician: <strong>${item.clinicianName}</strong></div>`;
            }
            if (item.analysisDate !== 'N/A') {
                patientDetailsHTML += `<div style="font-size: 0.8em; color: var(--text-secondary);">Date: <strong>${item.analysisDate}</strong></div>`;
            }
            
            patientDetailsHTML += '</div>';
        }

        historyItem.innerHTML = `
            <div class="history-item-info">
                <div class="history-item-prediction" style="color: ${predictionColor};">
                    ${item.prediction.toUpperCase()}
                </div>
                <div class="history-item-time">${item.timestamp}</div>
                ${patientDetailsHTML}
                <button class="history-detail-btn" data-id="${item.id}" style="margin-top: 8px; padding: 6px 12px; background: ${predictionColor}; color: white; border: none; border-radius: 4px; cursor: pointer; font-size: 0.85em; transition: opacity 0.2s;">
                    📋 View in Detail
                </button>
            </div>
            <div class="history-item-confidence">${item.confidence}%</div>
        `;
        
        historyList.appendChild(historyItem);
        
        // Add event listener to View in Detail button
        const detailBtn = historyItem.querySelector('.history-detail-btn');
        detailBtn.addEventListener('click', () => {
            viewDetailedReport(item.id);
        });
        detailBtn.addEventListener('mouseover', (e) => {
            e.target.style.opacity = '0.8';
        });
        detailBtn.addEventListener('mouseout', (e) => {
            e.target.style.opacity = '1';
        });
    });
}

function clearPredictionHistory() {
    if (confirm('Are you sure you want to clear all prediction history?')) {
        predictionHistory = [];
        localStorage.removeItem('predictionHistory');
        updateHistoryDisplay();
    }
}

function clearPatientForm() {
    patientIDInput.value = '';
    patientAgeInput.value = '';
    clinicianNameInput.value = '';
    notesInput.value = '';
    // Keep today's date
    const today = new Date().toISOString().split('T')[0];
    analysisDateInput.value = today;
}

function viewDetailedReport(historyId) {
    // Open detailed report page with the history ID
    // The report page will load the data from localStorage using the ID
    window.open('/report?id=' + historyId, 'DetailedReport', 'width=1000,height=900,scrollbars=yes');
}

// ===========================
// UI Enhancements
// ===========================

// Add Enter key support for file input
document.addEventListener('keypress', (e) => {
    if (e.key === 'Enter' && submitBtn && !submitBtn.disabled) {
        submitImage();
    }
});
