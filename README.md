# 🩺 Diabetes Prediction with Machine Learning

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://python.org)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3+-orange.svg)](https://scikit-learn.org)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626.svg)](https://jupyter.org)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **Can we predict diabetes from medical indicators?**  
> A complete ML pipeline from raw data to production-ready model evaluation.

---

## 📋 Project Overview

This project builds a **binary classification model** to predict whether a patient is diabetic based on 8 medical features. It demonstrates a full end-to-end ML workflow including data cleaning, exploratory data analysis, model training, and evaluation.

**Dataset:** [Pima Indians Diabetes Database](https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database) — 768 patients, 8 features

---

## 🎯 Problem Statement

Early detection of diabetes is critical for patient outcomes. Using historical patient data, we train machine learning models to classify patients as diabetic (1) or non-diabetic (0) based on diagnostic measurements.

---

## 🛠️ Tech Stack

| Tool | Purpose |
|------|---------|
| **Python 3.10+** | Core language |
| **Pandas** | Data manipulation |
| **NumPy** | Numerical operations |
| **Matplotlib / Seaborn** | Data visualization |
| **scikit-learn** | ML models & evaluation |
| **Jupyter Notebook** | Interactive analysis |

---

## 📁 Project Structure

```
AI Project - Dataset/
│
├── diabetes.csv                  # Raw dataset
├── diabetes_analysis.ipynb       # Main analysis notebook
├── README.md                     # This file
└── plots/                        # Generated visualizations
    ├── 01_class_distribution.png
    ├── 02_feature_distributions.png
    ├── 03_correlation_heatmap.png
    ├── 04_boxplots.png
    ├── 05_confusion_matrices.png
    ├── 06_roc_curves.png
    └── 07_feature_importance.png
```

---

## 🔬 Methodology

### 1. Data Cleaning
- Identified **hidden missing values**: 5 features contained `0` values that are medically impossible (e.g., 0 BMI, 0 Blood Pressure)
- Replaced invalid zeros with **column medians** (robust to outliers)

### 2. Exploratory Data Analysis (EDA)
- Analyzed class distribution: **65% non-diabetic / 35% diabetic**
- Visualized feature distributions split by outcome
- Built correlation heatmap to identify key predictors
- Discovered **Glucose** is the strongest predictor of diabetes

### 3. Models Trained
- **Logistic Regression** — interpretable linear baseline
- **Random Forest** (100 estimators) — captures non-linear relationships

---

## 📊 Results

| Model | Accuracy | ROC-AUC |
|-------|----------|---------|
| Logistic Regression | ~77% | ~0.83 |
| **Random Forest** | **~79%** | **~0.85** |

### 🔑 Key Findings
1. **Glucose** is the #1 predictor of diabetes (most important feature)
2. **BMI** and **Age** are strong secondary predictors
3. **Random Forest** outperforms Logistic Regression on both metrics
4. Proper cleaning of hidden missing values significantly improved results

---

## 🚀 How to Run

```bash
# 1. Clone the repo
git clone https://github.com/YOUR_USERNAME/diabetes-ml-prediction.git
cd diabetes-ml-prediction

# 2. Install dependencies
pip install pandas numpy matplotlib seaborn scikit-learn jupyter

# 3. Launch the notebook
jupyter notebook diabetes_analysis.ipynb
```

---

## 💡 Future Improvements
- [ ] Hyperparameter tuning with `GridSearchCV`
- [ ] Try `XGBoost` / `LightGBM` for higher accuracy
- [ ] Handle class imbalance with SMOTE
- [ ] k-fold cross-validation for robust evaluation
- [ ] Deploy model with Flask or Streamlit

---

## 👤 Author

**[Your Name]**  
📧 [your.email@example.com]  
💼 [LinkedIn Profile](https://linkedin.com/in/your-handle)  
🐙 [GitHub](https://github.com/your-handle)

---

*⭐ If you found this project useful, please give it a star!*
