
# Drug Repurposing Using Drug-Target Interaction Data

## Project Overview
This project predicts drug-target interactions using machine learning models
on a processed subset of the BindingDB dataset.

## Workflow
1. Dataset Reduction
2. EDA
3. Feature Engineering
4. Baseline Models
5. Model Improvements
6. Result Comparison
7. Streamlit Deployment

## Models
- Logistic Regression
- Decision Tree
- Random Forest
- XGBoost

## Features
- Morgan Fingerprints
- Molecular Descriptors
- Protein Features
- CTD Descriptors

## Run
pip install -r requirements.txt

### Train
python src/train.py

### Streamlit
streamlit run app/streamlit_app.py
