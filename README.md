# Syntecxhub - Salary Prediction (Multiple Linear Regression)

This repository contains **Project 2: Salary Prediction**, developed as part of the Syntecxhub Machine Learning Internship Program (Week 1).

The project implements a **Multiple Linear Regression** model to predict candidate salaries based on their years of experience, test score, and interview performance.

---

## 📌 Project Overview
The goal of this project is to build a machine learning pipeline that preprocesses mixed text/numerical data and trains a Multiple Linear Regression model to predict candidate salaries.

### Key Highlights:
1. **Data Preprocessing & Cleaning**: Imputes missing values for candidate experience (blank $\rightarrow$ `"zero"`) and test scores (blank $\rightarrow$ median score). Converts word-based numbers (e.g., `"five"`, `"eleven"`) into integers using the `word2number` library.
2. **Model Evaluation & Comparison**: Trains both a Simple Linear Regression model (experience only) and a Multiple Linear Regression model (all features) and compares their performance.
3. **Model Export**: Serializes the best performing model into a pickle file (`salary_prediction_model.pkl`) for deployment.

---

## 📊 Dataset Features
The dataset contains candidate records with the following variables:
* `experience`: Years of experience (mix of words and missing values)
* `test_score(out of 10)`: Candidate score on a written test (out of 10)
* `interview_score(out of 10)`: Candidate score on a personal interview (out of 10)
* `salary($)` (Target): Predicted candidate salary

---

## 📈 Model Performance
The models were trained on an 80/20 split and evaluated on the test set:

| Model | R² Score | RMSE |
| :--- | :--- | :--- |
| **Single Feature (Experience only)** | `0.528` *(approx)* | `8529.135` *(approx)* |
| **Multiple Features (All inputs)** | **`0.816`** | **`5362.651`** |

* **Analysis**: The Multiple Feature model performs significantly better ($R^2 = 0.816$) because it accounts for the candidate's skills (test scores) and communication ability (interview scores) in addition to their tenure.

---

## 🚀 How to Run the Project

### 1. Prerequisites
Ensure you have Python installed along with the following packages:
```bash
pip install numpy pandas matplotlib seaborn scikit-learn word2number
```

### 2. Run the Notebook
Open and run all cells in the Jupyter notebook:
[Salary_Prediction.ipynb](Salary_Prediction.ipynb)

### 3. Load Saved Model
You can load the trained model in any python script to run predictions:
```python
import pickle
import numpy as np

# Load model
with open('salary_prediction_model.pkl', 'rb') as file:
    model = pickle.load(file)

# Candidate: 2 years experience, 9 test score, 6 interview score
candidate = np.array([[2, 9, 6]])
predicted_salary = model.predict(candidate)
print(f"Predicted Salary: ${predicted_salary[0]:,.2f}")
```
