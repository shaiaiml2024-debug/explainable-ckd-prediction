\# Explainable Machine Learning Framework for Chronic Kidney Disease Prediction



\## Project Overview

This project develops an explainable machine learning framework to predict Chronic Kidney Disease (CKD) using clinical parameters. It uses the UCI Chronic Kidney Disease dataset and provides a Streamlit dashboard for predictions, model evaluation, and explainability.



\*\*Note:\*\* This is an academic research prototype, not a medical diagnostic tool.



\## Dataset

\- Source: UCI Machine Learning Repository – Chronic Kidney Disease

\- Records: 400

\- Input features: 24 clinical parameters

\- Target classes: CKD and Not CKD



\## Machine Learning Algorithms

\- Logistic Regression

\- Decision Tree

\- Random Forest



\## Model Evaluation

Models were evaluated using stratified 5-fold cross-validation.



| Model | Accuracy | Precision | Recall | F1-score |

|---|---:|---:|---:|---:|

| Logistic Regression | 99.25% | 99.61% | 99.20% | 99.39% |

| Decision Tree | 97.50% | 97.62% | 98.40% | 98.01% |

| Random Forest | 99.25% | 99.22% | 99.60% | 99.40% |



These results are from the available dataset and require external validation before any real-world use.



\## Explainability

SHAP (SHapley Additive exPlanations) is used to understand how clinical features influence model predictions.



\## Dashboard Features

\- CKD prediction using clinical parameters

\- Prediction probability

\- Model performance comparison

\- Confusion matrix visualization

\- SHAP-based explainability

\- CSV report export



\## Technologies Used

\- Python

\- Pandas and NumPy

\- Scikit-learn

\- SHAP

\- Streamlit

\- Matplotlib



\## Project Structure

\- `app.py` – Streamlit dashboard

\- `preprocess.py` – Data preprocessing

\- `train\_model.py` – Model training

\- `validate\_model.py` – Cross-validation

\- `explain.py` – SHAP explainability

\- `audit\_dataset.py` – Dataset audit

\- `dataset/` – Dataset files

\- `models/` – Saved models and preprocessor

\- `outputs/` – Evaluation results and visualizations

\- `Screenshots/` – Dashboard screenshots



\## Run Locally



```bash

git clone https://github.com/shaiaiml2024-debug/explainable-ckd-prediction.git

cd explainable-ckd-prediction

python -m venv venv

```



Activate the environment on Windows:



```powershell

venv\\Scripts\\activate

```



Install dependencies:



```bash

pip install -r requirements.txt

```



Run the dashboard:



```bash

streamlit run app.py

```



\## Future Enhancements

\- External dataset validation

\- Additional machine learning models

\- Improved explainability visualizations

\- Further testing across diverse datasets



