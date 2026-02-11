# 🏥 Diabetes Risk Assessment — ANN & CNN Models

An end-to-end machine learning pipeline for predicting diabetes risk from patient health data, featuring both ANN and CNN architectures with a Flask web application for interactive predictions.

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15+-orange?logo=tensorflow)
![Flask](https://img.shields.io/badge/Flask-3.0+-green?logo=flask)
![License](https://img.shields.io/badge/License-MIT-yellow)

## Overview

This project predicts the likelihood of diabetes based on diagnostic measurements. It implements two deep learning approaches:

- **Artificial Neural Network (ANN)** — Multi-layer perceptron with batch normalisation, dropout regularisation, and polynomial feature engineering → **87% accuracy**
- **Convolutional Neural Network (CNN)** — 1D convolutions over health feature vectors for pattern detection → **86% accuracy**

Both models are trained on an extended Pima Indians Diabetes dataset (10,000+ records) with an additional urine biomarker feature.

## Project Structure

```
diabetes-risk-assessment/
├── model/
│   ├── train_ann.py          # ANN training pipeline
│   └── train_cnn.py          # CNN training pipeline
├── app/
│   ├── app.py                # Flask web application
│   └── templates/
│       ├── index.html        # Input form
│       └── result.html       # Prediction result
├── data/
│   └── finalmod.csv          # Training dataset
├── requirements.txt
└── README.md
```

## Key Features

- **KNN Imputation** for handling missing values instead of simple mean/median
- **Polynomial Feature Engineering** (degree 2, interaction-only) to capture non-linear relationships
- **MinMax Scaling** for normalised input features
- **Callbacks**: Early stopping, learning rate reduction, model checkpointing
- **Comprehensive Evaluation**: Confusion matrix, ROC curve, precision-recall curve, classification report

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Train the ANN Model
```bash
python model/train_ann.py
```

### 3. Train the CNN Model
```bash
python model/train_cnn.py
```

### 4. Run the Web App
```bash
python app/app.py
```
Then open `http://localhost:5000` in your browser.

## Model Architecture

### ANN (87% Accuracy)
```
Input (45 polynomial features) → Dense(256) → BN → Dropout(0.3) →
Dense(128) → BN → Dropout(0.3) → Dense(128) → BN → Dropout(0.3) →
Dense(64) → BN → Dropout(0.3) → Dense(64) → BN → Dropout(0.3) →
Dense(32) → BN → Dropout(0.3) → Dense(32) → BN → Dropout(0.3) →
Dense(16) → BN → Dropout(0.3) → Dense(1, sigmoid)
```

### CNN (86% Accuracy)
```
Input (9 features × 1) → Conv1D(64) → MaxPool → Dropout(0.1) →
Conv1D(32) → MaxPool → Dropout(0.1) → Conv1D(16) → MaxPool →
Dropout(0.1) → Flatten → Dense(8) → Dropout(0.1) → Dense(1, sigmoid)
```

## Results

| Model | Accuracy | Precision | Recall | F1-Score |
|-------|----------|-----------|--------|----------|
| ANN   | 87%      | 0.85      | 0.82   | 0.83     |
| CNN   | 86%      | 0.84      | 0.80   | 0.82     |

## Dataset

Extended Pima Indians Diabetes dataset with 9 input features:
- Pregnancies, Glucose, Blood Pressure, Skin Thickness, Insulin, BMI, Diabetes Pedigree Function, Age, Urine biomarker

## Technologies

Python · TensorFlow/Keras · Scikit-learn · Pandas · NumPy · Matplotlib · Seaborn · Flask

## License

MIT License
