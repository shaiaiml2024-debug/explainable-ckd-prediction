
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt
import os

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="CKD Prediction System",
    page_icon="🩺",
    layout="wide"
)

# --------------------------------------------------
# 2. LOAD SAVED FILES
# --------------------------------------------------

@st.cache_resource
def load_models():
    model = joblib.load("models/best_model.pkl")
    preprocessor = joblib.load("models/preprocessor.pkl")
    explainer = shap.TreeExplainer(model)
    return model, preprocessor, explainer


@st.cache_data
def load_evaluation_data():
    X_test = joblib.load("outputs/X_test.pkl")
    y_test = joblib.load("outputs/y_test.pkl")
    feature_names = joblib.load("outputs/feature_names.pkl")

    X_test_df = pd.DataFrame(
        X_test,
        columns=feature_names
    )

    return X_test_df, y_test, feature_names


model, preprocessor, explainer = load_models()
X_test_df, y_test, feature_names = load_evaluation_data()


# --------------------------------------------------
# 3. SHAP HELPER FUNCTIONS
# --------------------------------------------------

def get_class1_values(shap_values):
    """Extract SHAP values for CKD class (class 1)."""

    if isinstance(shap_values, list):
        return np.asarray(shap_values[1])

    shap_values = np.asarray(shap_values)

    if shap_values.ndim == 3:
        return shap_values[:, :, 1]

    return shap_values


def get_class1_base_value(base_value):
    """Extract expected value for CKD class."""

    base_value = np.asarray(base_value)

    if base_value.ndim > 0 and base_value.size > 1:
        return float(base_value.reshape(-1)[1])

    return float(base_value.reshape(-1)[0])


@st.cache_data
def get_global_shap_values():
    raw_values = explainer.shap_values(X_test_df)
    return get_class1_values(raw_values)


# --------------------------------------------------
# 4. HEADER
# --------------------------------------------------

st.title("🩺 Chronic Kidney Disease Prediction")
st.write(
    "An Explainable Machine Learning Framework "
    "for CKD Prediction Using Clinical Parameters"
)

st.warning(
    "Academic research prototype only. "
    "This application is not a medical diagnostic tool."
)

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select a section",
    [
        "Prediction",
        "Model Performance",
        "SHAP Explainability",
        "About Project"
    ]
)


# --------------------------------------------------
# 5. PREDICTION PAGE
# --------------------------------------------------

if page == "Prediction":

    st.header("Enter Clinical Parameters")

    st.write(
        "Enter the sample clinical values below to test "
        "the machine learning model."
    )

    with st.form("ckd_form"):

        col1, col2, col3 = st.columns(3)

        with col1:
            age = st.number_input("Age", 1, 120, 45)
            bp = st.number_input("Blood Pressure", 40, 250, 80)
            sg = st.selectbox(
                "Specific Gravity",
                [1.005, 1.010, 1.015, 1.020, 1.025]
            )
            al = st.selectbox("Albumin", [0, 1, 2, 3, 4, 5])
            su = st.selectbox("Sugar", [0, 1, 2, 3, 4, 5])
            bgr = st.number_input(
                "Blood Glucose Random",
                0.0, 1000.0, 120.0
            )
            bu = st.number_input("Blood Urea", 0.0, 500.0, 40.0)
            sc = st.number_input(
                "Serum Creatinine",
                0.0, 100.0, 1.2
            )

        with col2:
            sod = st.number_input("Sodium", 0.0, 200.0, 140.0)
            pot = st.number_input("Potassium", 0.0, 20.0, 4.5)
            hemo = st.number_input("Hemoglobin", 0.0, 30.0, 13.0)
            pcv = st.number_input(
                "Packed Cell Volume",
                0.0, 100.0, 40.0
            )
            wbcc = st.number_input(
                "White Blood Cell Count",
                0.0, 50000.0, 8000.0
            )
            rbcc = st.number_input(
                "Red Blood Cell Count",
                0.0, 10.0, 5.0
            )
            rbc = st.selectbox(
                "Red Blood Cells",
                ["normal", "abnormal"]
            )
            pc = st.selectbox(
                "Pus Cells",
                ["normal", "abnormal"]
            )

        with col3:
            pcc = st.selectbox(
                "Pus Cell Clumps",
                ["notpresent", "present"]
            )
            ba = st.selectbox(
                "Bacteria",
                ["notpresent", "present"]
            )
            htn = st.selectbox("Hypertension", ["no", "yes"])
            dm = st.selectbox("Diabetes Mellitus", ["no", "yes"])
            cad = st.selectbox(
                "Coronary Artery Disease",
                ["no", "yes"]
            )
            appet = st.selectbox("Appetite", ["good", "poor"])
            pe = st.selectbox("Pedal Edema", ["no", "yes"])
            ane = st.selectbox("Anemia", ["no", "yes"])

        submitted = st.form_submit_button(
            "Predict CKD",
            width="stretch"
        )

    if submitted:

        input_data = pd.DataFrame([{
            "age": age,
            "bp": bp,
            "sg": sg,
            "al": al,
            "su": su,
            "rbc": rbc,
            "pc": pc,
            "pcc": pcc,
            "ba": ba,
            "bgr": bgr,
            "bu": bu,
            "sc": sc,
            "sod": sod,
            "pot": pot,
            "hemo": hemo,
            "pcv": pcv,
            "wbcc": wbcc,
            "rbcc": rbcc,
            "htn": htn,
            "dm": dm,
            "cad": cad,
            "appet": appet,
            "pe": pe,
            "ane": ane
        }])

        try:
            processed_data = preprocessor.transform(input_data)

            prediction = model.predict(processed_data)[0]
            probabilities = model.predict_proba(processed_data)[0]

            st.divider()
            st.header("Prediction Result")

            metric1, metric2 = st.columns(2)

            with metric1:
                st.metric(
                    "Model Prediction",
                    "CKD" if prediction == 1 else "Non-CKD"
                )

            with metric2:
                st.metric(
                    "Model-estimated CKD probability",
                    f"{probabilities[1] * 100:.2f}%"
                )

            if prediction == 1:
                st.error("The model classified this sample as CKD.")
            else:
                st.success(
                    "The model classified this sample as Non-CKD."
                )

            st.caption(
                "This is a model output, not a clinically validated "
                "risk estimate or medical diagnosis."
            )

            # Individual SHAP explanation
            st.subheader("Why did the model make this prediction?")

            local_raw_values = explainer.shap_values(processed_data)
            local_values = get_class1_values(local_raw_values)[0]

            local_base = get_class1_base_value(
                explainer.expected_value
            )

            explanation_df = pd.DataFrame({
                "Feature": feature_names,
                "SHAP Impact": local_values
            })

            explanation_df["Absolute Impact"] = (
                explanation_df["SHAP Impact"].abs()
            )

            explanation_df = explanation_df.sort_values(
                "Absolute Impact",
                ascending=False
            ).head(10).sort_values("SHAP Impact")

            fig, ax = plt.subplots(figsize=(9, 5))

            ax.barh(
                explanation_df["Feature"],
                explanation_df["SHAP Impact"]
            )

            ax.axvline(0, color="black", linewidth=0.8)
            ax.set_xlabel("SHAP impact on model output")
            ax.set_title("Top Feature Contributions for This Prediction")

            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

            st.write(
                "Positive SHAP values push the model output "
                "towards CKD; negative values push it away from CKD."
            )

            # Download report
            report = input_data.copy()
            report["Model Prediction"] = (
                "CKD" if prediction == 1 else "Non-CKD"
            )
            report["Model Estimated CKD Probability"] = (
                round(float(probabilities[1]) * 100, 2)
            )

            st.download_button(
                "Download Prediction Report",
                data=report.to_csv(index=False).encode("utf-8"),
                file_name="ckd_prediction_report.csv",
                mime="text/csv"
            )

        except Exception as e:
            st.error(f"Prediction or explanation error: {e}")


# --------------------------------------------------
# 6. MODEL PERFORMANCE PAGE
# --------------------------------------------------

elif page == "Model Performance":

    st.header("Machine Learning Model Performance")

    results_path = "outputs/model_comparison.csv"

    if os.path.exists(results_path):

        results = pd.read_csv(results_path)

        st.subheader("Model Comparison")

        st.dataframe(
            results.style.format({
                "Accuracy": "{:.2%}",
                "Precision": "{:.2%}",
                "Recall": "{:.2%}",
                "F1 Score": "{:.2%}",
                "ROC AUC": "{:.2%}"
            }),
            width="stretch"
        )

        st.subheader("Accuracy Comparison")

        fig, ax = plt.subplots(figsize=(9, 4))

        ax.bar(
            results["Model"],
            results["Accuracy"] * 100
        )

        ax.set_ylabel("Accuracy (%)")
        ax.set_ylim(0, 105)
        ax.set_title("Accuracy of Machine Learning Models")
        plt.xticks(rotation=15)
        plt.tight_layout()

        st.pyplot(fig)
        plt.close(fig)

        st.subheader("Confusion Matrix")

        predictions = model.predict(X_test_df.to_numpy())

        cm = confusion_matrix(y_test, predictions)

        fig, ax = plt.subplots(figsize=(5, 4))

        ax.imshow(cm)

        

        ax.set_title("Random Forest Confusion Matrix")
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("Actual Label")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Non-CKD", "CKD"])
        ax.set_yticklabels(["Non-CKD", "CKD"])

        for i in range(2):
            for j in range(2):
                ax.text(
                    j, i, str(cm[i, j]),
                    ha="center",
                    va="center"
                )

        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        st.caption(
            "Metrics are based on the current held-out test split. "
            "Further validation is required before drawing conclusions "
            "about performance on new populations."
        )

    else:
        st.error("Model comparison file was not found.")


# --------------------------------------------------
# 7. SHAP EXPLAINABILITY PAGE
# --------------------------------------------------

elif page == "SHAP Explainability":

    st.header("Explainable AI - SHAP Analysis")

    st.write(
        "SHAP estimates how individual features contribute "
        "to the model output."
    )

    with st.spinner("Calculating SHAP feature importance..."):

        shap_values = get_global_shap_values()

    # Global feature importance
    importance = np.mean(
        np.abs(shap_values),
        axis=0
    )

    importance_df = pd.DataFrame({
        "Feature": feature_names,
        "Mean Absolute SHAP": importance
    }).sort_values(
        "Mean Absolute SHAP",
        ascending=False
    )

    st.subheader("Top 10 Important Features")

    st.dataframe(
        importance_df.head(10),
        width="stretch"
    )

    fig, ax = plt.subplots(figsize=(9, 5))

    top_features = importance_df.head(10).sort_values(
        "Mean Absolute SHAP"
    )

    ax.barh(
        top_features["Feature"],
        top_features["Mean Absolute SHAP"]
    )

    ax.set_xlabel("Mean absolute SHAP value")
    ax.set_title("Global Feature Importance")

    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    # Existing SHAP summary plot
    st.subheader("SHAP Summary Plot")

    if os.path.exists("outputs/shap_summary.png"):
        st.image(
            "outputs/shap_summary.png",
            caption="SHAP Beeswarm Summary Plot",
            width="stretch"
        )
    else:
        st.info(
            "Run explain.py to generate outputs/shap_summary.png."
        )

    st.markdown("""
    **How to interpret SHAP:**

    - Positive SHAP values push the model output towards CKD.
    - Negative SHAP values push the model output away from CKD.
    - Larger absolute SHAP values indicate greater influence.
    - SHAP describes model behaviour, not medical causation.
    """)


# --------------------------------------------------
# 8. ABOUT PROJECT PAGE
# --------------------------------------------------

elif page == "About Project":

    st.header("About the Project")

    st.subheader("Project Title")

    st.write(
        "An Explainable Machine Learning Framework "
        "for Chronic Kidney Disease Prediction "
        "Using Clinical Parameters"
    )

    st.subheader("Project Objective")

    st.write(
        "To develop an academic machine learning prototype "
        "that classifies CKD and Non-CKD samples using clinical "
        "features and explains model outputs using SHAP."
    )

    st.subheader("Dataset")

    st.write(
        "UCI Chronic Kidney Disease dataset"
    )

    st.write("Total records: 400")
    st.write("Clinical input features: 24")
    st.write("CKD records: 250")
    st.write("Non-CKD records: 150")

    st.subheader("Algorithms Used")

    st.markdown("""
    - Logistic Regression
    - Decision Tree
    - Random Forest
    """)

    st.subheader("Technologies Used")

    st.markdown("""
    - Python
    - Pandas and NumPy
    - Scikit-learn
    - SHAP
    - Matplotlib
    - Streamlit
    """)

    st.subheader("Limitations")

    st.write(
        "This project uses a small public dataset. Its results "
        "may not generalize to other populations or clinical settings. "
        "It has not been clinically validated and must not be used "
        "for diagnosis or treatment decisions."
    )


# --------------------------------------------------
# 9. FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "CKD Prediction System | Academic AIML Project | "
    "Not intended for medical diagnosis."
)
