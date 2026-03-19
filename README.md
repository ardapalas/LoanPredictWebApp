# Loan Predict Web Service

A full-stack machine learning web application that predicts loan approval using a PyTorch neural network. Users fill out a form with their financial and personal details, and the model returns an approval prediction with a confidence score.

**Live Demo:** [Coming Soon]

## Overview

This project covers the complete ML pipeline — from data exploration and model training to deployment as a web application. Built with FastAPI backend and a clean HTML/CSS/JS frontend.

## Dataset

**Source:** [Credit Risk & Loan Default Analysis Dataset](https://www.kaggle.com/datasets/algozee/credit-risk-and-loan-default-analysis-dataset)

5,000 samples with 10 features including age, income, credit score, loan amount, employment type, education level, city, and gender. Target variable: `LoanApproved` (binary).

## Model

A feedforward neural network built with PyTorch:

```
Input (12) → Linear(20) → ReLU → Dropout(0.3)
           → Linear(20) → ReLU → Dropout(0.3)
           → Linear(20) → ReLU
           → Linear(1) → BCEWithLogitsLoss
```

### Training Details

| Parameter | Value |
|-----------|-------|
| Optimizer | Adam (lr=0.001) |
| Loss | BCEWithLogitsLoss |
| Epochs | 501 |
| Train/Test Split | 75% / 25% |
| Preprocessing | StandardScaler on all 12 features |

### Results

| Metric | Train | Test |
|--------|-------|------|
| Accuracy | ~96% | ~95% |

### Confusion Matrix

|  | Predicted: No | Predicted: Yes |
|--|--------------|----------------|
| Actual: No | 901 | 12 |
| Actual: Yes | 33 | 248 |

## Feature Engineering

Categorical variables were one-hot encoded:

- **EmploymentType** → Self-Employed, Unemployed (Employed as baseline)
- **City** → Houston, New York, San Francisco (Chicago as baseline)
- **Gender** → Male (Female as baseline)
- **Education** → Integer encoded (0: High School → 4: PhD)

Final feature set (12 features): Age, Income, LoanAmount, CreditScore, YearsExperience, Education, EmploymentType_Self-Employed, EmploymentType_Unemployed, City_Houston, City_New York, City_San Francisco, Gender_Male

## Tech Stack

- **Model:** PyTorch, scikit-learn, torchmetrics
- **Backend:** FastAPI, Uvicorn
- **Frontend:** HTML, CSS, JavaScript
- **Data:** Pandas, NumPy, Matplotlib, Seaborn

## Project Structure

```
LoanPredictWebApp/
├── main.py                          # FastAPI backend
├── models/
│   ├── model.pth                    # Trained model weights
│   └── scaler.pkl                   # StandardScaler
├── static/
│   ├── index.html                   # Frontend UI
│   ├── style.css                    # Styling
│   └── app.js                       # Frontend logic
├── Credit_Risk_ANN.ipynb            # Model training notebook
├── loan_risk_prediction_dataset.csv # Dataset
├── requirements.txt
└── README.md
```

## Setup & Run

```bash
git clone https://github.com/ardapalas/LoanPredictWebApp.git
cd LoanPredictWebApp
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --reload
```

Open `http://127.0.0.1:8000` in your browser.

## Lessons Learned

- **StandardScaler must be saved and reused at inference.** Without the same scaler, predictions are meaningless.
- **`torch.compile()` crashes kernels on macOS** — avoid it for small-scale CPU training.
- **Never use `torch.round()` in loss computation** — it kills gradients. Use it only for accuracy metrics.
- **SMOTE didn't significantly improve results** with a 4:1 class imbalance — the model handled it well without oversampling.
- **Dropout (0.3) helped reduce overfitting** — train and test loss curves stayed closer together.

## Author

ARDALP — Mathematics & Computer Science Student at Istanbul Kültür University
