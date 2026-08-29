# 🧠 NeuroScan — Parkinson's Disease Detection via Deep Neural Networks

[![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12-blue?logo=python)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange?logo=tensorflow)](https://tensorflow.org/)
[![Keras](https://img.shields.io/badge/Keras-Deep%20Learning-red?logo=keras)](https://keras.io/)
[![Flask](https://img.shields.io/badge/Flask-Web%20API-black?logo=flask)](https://flask.palletsprojects.com/)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/)

> **An end-to-end intelligent biomedical clinical decision-support platform for non-invasive Parkinson's disease screening using 22 voice acoustic biomarkers, deep neural network classification, and Explainable AI (SHAP).**

---

## 📌 Table of Contents
- [Overview](#-overview)
- [Key Features](#-key-features)
- [Model Performance Benchmark](#-model-performance-benchmark)
- [Deep Neural Network Architecture](#-deep-neural-network-architecture)
- [Project Structure](#-project-structure)
- [Google Colab Quickstart](#-google-colab-quickstart)
- [Local Installation & Web Application](#-local-installation--web-application)
- [Explainable AI (SHAP Analysis)](#-explainable-ai-shap-analysis)
- [Mini Project Report](#-mini-project-report)
- [References](#-references)

---

## 🔬 Overview

Parkinson's Disease (PD) is a progressive neurodegenerative movement disorder characterized by dopamine deficiency in the *substantia nigra*. While clinical diagnosis traditionally relies on late-stage motor examinations, **vocal impairment (hypokinetic dysarthria)** manifests in over **90% of individuals at early prodromal stages**.

**NeuroScan** parameterizes 22 vocal acoustic features across:
1. **Fundamental Frequency:** `MDVP:Fo(Hz)`, `MDVP:Fhi(Hz)`, `MDVP:Flo(Hz)`
2. **Frequency Jitter:** `MDVP:Jitter(%)`, `MDVP:Jitter(Abs)`, `MDVP:RAP`, `MDVP:PPQ`, `Jitter:DDP`
3. **Amplitude Shimmer:** `MDVP:Shimmer`, `MDVP:Shimmer(dB)`, `Shimmer:APQ3`, `Shimmer:APQ5`, `MDVP:APQ`, `Shimmer:DDA`
4. **Harmonic Turbulence:** `NHR`, `HNR`
5. **Nonlinear Dynamical Chaos:** `RPDE`, `DFA`, `spread1`, `spread2`, `D2`, `PPE`

---

## 🏆 Model Performance Benchmark

Evaluated on the stratified held-out test partition ($N=39$, 80/20 train/test split):

| Classification Model | Test Accuracy | Precision | Recall (Sensitivity) | F1-Score | ROC AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | 92.31% | 93.33% | 96.55% | 94.92% | 94.83% |
| **Support Vector Machine (RBF)** | 92.31% | 90.63% | 100.00% | 95.08% | 96.55% |
| **Random Forest (N=100)** | 92.31% | 93.33% | 96.55% | 94.92% | 95.17% |
| **Deep Neural Network (Proposed)** | **94.87%** | **96.55%** | **96.55%** | **96.55%** | **0.9862** |

---

## 🏗️ Deep Neural Network Architecture

```
Input (22 Acoustic Biomarkers)
   │
   ▼
Dense (128 units, ReLU) ──> Batch Normalization ──> Dropout (0.3)
   │
   ▼
Dense (64 units, ReLU)  ──> Batch Normalization ──> Dropout (0.2)
   │
   ▼
Dense (32 units, ReLU)
   │
   ▼
Dense (16 units, ReLU)
   │
   ▼
Output (1 unit, Sigmoid) ──> Binary Cross-Entropy (Parkinson's Probability)
```

- **Optimizer:** Adam (Initial learning rate $\eta = 0.001$)
- **Callbacks:** `EarlyStopping(patience=15, restore_best_weights=True)` and `ReduceLROnPlateau(patience=5, factor=0.5)`

---

## 📁 Project Structure

```
DLT Project/
├── NeuroScan_Parkinsons_Google_Colab.ipynb  # 🚀 Self-contained Colab notebook (Gradio UI included)
├── Parkinson_Disease_Prediction.ipynb       # 📓 Exploratory & development notebook
├── NeuroScan_Parkinsons_Mini_Project_Report.docx # 📄 Complete academic Word report with IEEE citations
├── generate_report.py                      # 🛠️ Report generation automation script
├── parkinsons.csv                          # 📊 UCI Parkinson's benchmark voice dataset
├── parkinsons_model.keras                  # 🧠 Trained Keras Deep Neural Network
├── scaler.pkl                              # ⚖️ Fitted StandardScaler pipeline
├── start.bat                               # ⚡ Windows 1-click web app launcher
├── images/                                 # 📈 High-resolution benchmark figures
│   ├── model_comparison.png
│   ├── training_curves.png
│   ├── confusion_matrix.png
│   ├── roc_curve.png
│   ├── shap_importance.png
│   └── dnn_architecture.png
└── parkinsons_app/                         # 🌐 Full-stack Web Application
    ├── backend/
    │   ├── app.py                          # Flask REST API server
    │   ├── requirements.txt                # Python backend dependencies
    │   └── precomputed_stats.json          # Precomputed dataset metrics
    ├── frontend/
    │   └── index.html                      # Single Page Application (Light/Dark theme)
    ├── start.bat                           # App launcher for Windows
    └── start.sh                            # App launcher for Linux/macOS
```

---

## 🚀 Google Colab Quickstart

1. Open [Google Colab](https://colab.research.google.com/).
2. Click **Upload** and upload `NeuroScan_Parkinsons_Google_Colab.ipynb`.
3. Click **`Runtime` -> `Run all`** (`Ctrl + F9`).
4. The notebook will automatically download data, train all models, visualize SHAP importance, and launch an interactive Gradio web UI.

---

## 💻 Local Installation & Web Application

### Option 1: Double-Click Launcher (Windows)
Double-click [`start.bat`](start.bat) to launch the backend server and automatically open the application in your browser at `http://localhost:5000`.

### Option 2: Manual Terminal Execution
```bash
# Navigate to backend directory
cd parkinsons_app/backend

# Install dependencies
pip install -r requirements.txt

# Run Flask server
python app.py
```
Open **[http://localhost:5000](http://localhost:5000)** in your browser.

---

## 🔍 Explainable AI (SHAP Analysis)

Using **SHapley Additive exPlanations (SHAP)**, the global feature importance rankings show that nonlinear fundamental frequency dynamic parameters (`spread1`, `PPE`, `RPDE`, `DFA`) are the strongest clinical discriminators of vocal fold deterioration.

---

## 📄 Mini Project Report

A complete formatted academic project report following the NBA Outcome-Based Education (OBE) guidelines is available in:
- `NeuroScan_Parkinsons_Mini_Project_Report.docx`

Includes:
- Front Page & Abstract
- PO1–PO12 & PSO1–PSO2 Outcome Mapping Matrix
- Chapter 1: Introduction & Scope
- Chapter 2: Literature Survey
- Chapter 3: Methodology & Neural Architecture
- Chapter 4: Implementation & Training
- Chapter 5: Results & Performance Analysis
- Chapter 6: Conclusion & Future Enhancements
- References (IEEE format)

---

## 📚 References

1. Little, M. A., et al. "Exploiting Nonlinear Recurrence and Fractal Scaling Properties for Voice Disorder Detection," *BioMedical Engineering OnLine*, 2007.
2. Sakar, C. O., et al. "A Hybrid Vocal Feature Selection Approach to Parkinson's Disease Detection," *IEEE Transactions on Information Technology in Biomedicine*, 2013.
3. Lundberg, S. M., & Lee, S.-I. "A Unified Approach to Interpreting Model Predictions," *NeurIPS*, 2017.
