import streamlit as st
import pandas as pd
import joblib
from PIL import Image

st.set_page_config(
    page_title="Drug Repurposing ML",
    layout="wide"
)

st.title("💊 Drug Target Interaction Prediction")

st.markdown(
    """
This system predicts whether a drug molecule is likely
to interact with a target protein using Machine Learning.
"""
)

# ---------------------------------------------------
# LOAD MODEL
# ---------------------------------------------------

model = joblib.load(
    "models/best_model.pkl"
)

# ---------------------------------------------------
# SIDEBAR
# ---------------------------------------------------

st.sidebar.title("Project Information")

st.sidebar.info(
    """
Machine Learning-Based Drug Repurposing

Models Used:
- Logistic Regression
- Decision Tree
- Random Forest
- XGBoost

Dataset:
BindingDB
"""
)

# ---------------------------------------------------
# USER INPUTS
# ---------------------------------------------------

st.header("Input Molecular Features")

protein_length = st.number_input(
    "Protein Length",
    min_value=1,
    value=400
)

molwt = st.number_input(
    "Molecular Weight",
    min_value=0.0,
    value=350.0
)

logp = st.number_input(
    "LogP",
    value=2.5
)

tpsa = st.number_input(
    "TPSA",
    min_value=0.0,
    value=75.0
)

# ---------------------------------------------------
# INPUT DATA
# ---------------------------------------------------

input_data = {

    "protein_length": protein_length,

    "MolWt": molwt,

    "LogP": logp,

    "TPSA": tpsa,

    "HDonors": 2,

    "HAcceptors": 4,

    "RotatableBonds": 5,

    "RingCount": 2
}

amino_acids = list(
    "ACDEFGHIKLMNPQRSTVWY"
)

for aa in amino_acids:

    input_data[f"AA_{aa}"] = 0

for i in range(1024):

    input_data[f"FP_{i}"] = 0

input_df = pd.DataFrame([input_data])

model_features = model.feature_names_in_

for col in model_features:

    if col not in input_df.columns:

        input_df[col] = 0

input_df = input_df[model_features]

# ---------------------------------------------------
# PREDICTION
# ---------------------------------------------------

if st.button("Predict"):

    prediction = model.predict(input_df)[0]

    probability = model.predict_proba(
        input_df
    )[0][1]

    st.subheader("Prediction Result")

    if prediction == 1:

        st.success("Likely Drug-Target Interaction")

    else:

        st.error("No Significant Interaction")

    st.metric(
        "Interaction Probability",
        f"{probability*100:.2f}%"
    )

# ---------------------------------------------------
# SHOW MODEL RESULTS
# ---------------------------------------------------

st.header("Model Performance")

results_df = pd.read_csv(
    "reports/model_results.csv"
)

st.dataframe(results_df)

# ---------------------------------------------------
# FEATURE IMPORTANCE IMAGE
# ---------------------------------------------------

st.header("Top Important Features")

try:

    image = Image.open(
        "reports/feature_importance.png"
    )

    st.image(image)

except:

    st.warning("Feature importance image not found")

# ---------------------------------------------------
# SHAP IMAGE
# ---------------------------------------------------

st.header("SHAP Explainability")

try:

    image = Image.open(
        "reports/shap_summary.png"
    )

    st.image(image)

except:

    st.warning("SHAP summary image not found")