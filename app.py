import os
import joblib
import shap
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.metrics import confusion_matrix

# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================
st.set_page_config(
    page_title="RenalAI | CKD Research Dashboard",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =========================================================
# 2. CUSTOM UI / UX STYLING
# =========================================================
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');

    :root {
        --navy: #102A43;
        --teal: #087E8B;
        --teal-light: #E8F5F5;
        --ink: #243B53;
        --muted: #627D98;
        --line: #D9E2EC;
        --surface: #FFFFFF;
        --canvas: #F5F8FA;
    }

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }

    .stApp {
        background: var(--canvas);
        color: var(--ink);
    }

    [data-testid="stHeader"] {
        background: rgba(245, 248, 250, 0.92);
    }

    [data-testid="stSidebar"] {
        background: #102A43;
        border-right: 1px solid #183B56;
    }

    [data-testid="stSidebar"] * {
        color: #F0F4F8 !important;
    }

    [data-testid="stSidebar"] [data-testid="stRadio"] label {
        padding: 10px 12px;
        border-radius: 10px;
        margin-bottom: 5px;
    }

    [data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
        background: rgba(255,255,255,0.10);
    }

    [data-testid="stSidebar"] hr {
        border-color: rgba(255,255,255,0.18);
    }

    h1, h2, h3 {
        font-family: 'Manrope', sans-serif !important;
        color: var(--navy) !important;
        letter-spacing: -0.4px;
    }

    h1 { font-weight: 800 !important; }
    h2, h3 { font-weight: 700 !important; }

    p, label, .stCaption {
        color: var(--ink);
    }

    [data-testid="stMetric"] {
        background: #FFFFFF;
        border: 1px solid var(--line);
        padding: 17px 18px;
        border-radius: 14px;
        box-shadow: 0 3px 12px rgba(16, 42, 67, 0.04);
    }

    [data-testid="stMetricLabel"] {
        color: var(--muted) !important;
        font-weight: 600;
    }

    [data-testid="stMetricValue"] {
        color: var(--navy) !important;
        font-family: 'Manrope', sans-serif;
        font-weight: 800;
    }

    div[data-testid="stForm"] {
        background: #FFFFFF;
        padding: 22px 24px 12px 24px;
        border: 1px solid var(--line);
        border-radius: 16px;
    }

    div.stButton > button, div.stFormSubmitButton > button,
    div[data-testid="stDownloadButton"] > button {
        background: var(--teal);
        color: white;
        border: 0;
        border-radius: 10px;
        padding: 0.62rem 1.15rem;
        font-weight: 700;
        transition: 0.2s ease;
    }

    div.stButton > button:hover, div.stFormSubmitButton > button:hover,
    div[data-testid="stDownloadButton"] > button:hover {
        background: #06636D;
        color: white;
        border: 0;
        transform: translateY(-1px);
    }

    [data-testid="stSelectbox"], [data-testid="stNumberInput"] {
        margin-bottom: 5px;
    }

    [data-testid="stTabs"] button {
        font-weight: 700;
    }

    .hero {
        background: linear-gradient(115deg, #102A43 0%, #155E75 100%);
        padding: 28px 30px;
        border-radius: 18px;
        color: white;
        margin: 4px 0 22px 0;
        box-shadow: 0 8px 24px rgba(16, 42, 67, 0.12);
    }

    .hero h1 {
        color: white !important;
        font-size: 2rem;
        margin: 0 0 7px 0;
    }

    .hero p {
        color: #D9EAF2 !important;
        margin: 0;
        font-size: 0.98rem;
    }

    .eyebrow {
        color: #A7DADC;
        text-transform: uppercase;
        font-size: 0.72rem;
        font-weight: 800;
        letter-spacing: 1.5px;
        margin-bottom: 8px;
    }

    .section-kicker {
        color: var(--teal);
        text-transform: uppercase;
        font-size: 0.72rem;
        font-weight: 800;
        letter-spacing: 1.25px;
        margin-bottom: 5px;
    }

    .info-card {
        background: #FFFFFF;
        border: 1px solid var(--line);
        border-radius: 14px;
        padding: 17px 19px;
        height: 100%;
    }

    .info-card .card-title {
        color: var(--muted);
        font-size: 0.82rem;
        font-weight: 700;
        margin-bottom: 8px;
    }

    .info-card .card-value {
        color: var(--navy);
        font-family: 'Manrope', sans-serif;
        font-size: 1.45rem;
        font-weight: 800;
    }

    .info-card .card-note {
        color: var(--muted);
        font-size: 0.78rem;
        margin-top: 5px;
    }

    .result-card {
        background: #FFFFFF;
        border: 1px solid var(--line);
        border-left: 5px solid var(--teal);
        border-radius: 14px;
        padding: 20px 22px;
        margin: 8px 0 15px 0;
    }

    .result-card.warning {
        border-left-color: #D97706;
    }

    .result-label {
        color: var(--muted);
        font-size: 0.78rem;
        font-weight: 800;
        letter-spacing: 1px;
        text-transform: uppercase;
    }

    .result-value {
        color: var(--navy);
        font-family: 'Manrope', sans-serif;
        font-size: 1.8rem;
        font-weight: 800;
        margin: 4px 0;
    }

    .small-muted {
        color: var(--muted);
        font-size: 0.84rem;
    }

    .footer {
        text-align: center;
        color: #829AB1;
        font-size: 0.78rem;
        padding: 20px 0 8px 0;
    }

    [data-testid="stDataFrame"] {
        border: 1px solid var(--line);
        border-radius: 12px;
        overflow: hidden;
    }

    @media (max-width: 768px) {
        .hero { padding: 22px; }
        .hero h1 { font-size: 1.55rem; }
        div[data-testid="stForm"] { padding: 14px; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# =========================================================
# 3. LOAD SAVED MODEL FILES
# =========================================================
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
    X_test_df = pd.DataFrame(X_test, columns=feature_names)
    return X_test_df, y_test, feature_names


model, preprocessor, explainer = load_models()
X_test_df, y_test, feature_names = load_evaluation_data()


# =========================================================
# 4. SHAP HELPERS
# =========================================================
def get_class1_values(shap_values):
    """Return SHAP values for CKD class (class 1)."""
    if isinstance(shap_values, list):
        return np.asarray(shap_values[1])

    values = np.asarray(shap_values)
    if values.ndim == 3:
        return values[:, :, 1]
    return values


def get_class1_base_value(base_value):
    """Return expected value for CKD class (class 1)."""
    values = np.asarray(base_value)
    if values.ndim > 0 and values.size > 1:
        return float(values.reshape(-1)[1])
    return float(values.reshape(-1)[0])


@st.cache_data
def get_global_shap_values():
    raw_values = explainer.shap_values(X_test_df)
    return get_class1_values(raw_values)


def section_heading(kicker, title, description=None):
    st.markdown(f'<div class="section-kicker">{kicker}</div>', unsafe_allow_html=True)
    st.subheader(title)
    if description:
        st.markdown(f'<p class="small-muted">{description}</p>', unsafe_allow_html=True)


# =========================================================
# 5. SIDEBAR NAVIGATION
# =========================================================
with st.sidebar:
    st.markdown(
        """
        <div style="padding: 12px 4px 18px 4px;">
            <div style="font-size: 2rem;">🩺</div>
            <div style="font-family:Manrope,sans-serif;font-size:1.25rem;font-weight:800;">
                RenalAI
            </div>
            <div style="font-size:0.76rem;color:#BCCCDC !important;">
                CKD Research Dashboard
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("---")
    st.markdown("**WORKSPACE**")
    page = st.radio(
        "Navigation",
        [
            "🏠 Overview",
            "🧪 Prediction",
            "📊 Model Performance",
            "🔎 SHAP Explainability",
            "ℹ️ About Project",
        ],
        label_visibility="collapsed",
    )
    st.markdown("---")
    st.markdown(
        """
        <div style="font-size:0.75rem;color:#BCCCDC !important;line-height:1.6;">
            <b>RESEARCH MODE</b><br>
            Academic prototype<br><br>
            Model outputs are not medical diagnoses.
        </div>
        """,
        unsafe_allow_html=True,
    )


# =========================================================
# 6. GLOBAL HEADER
# =========================================================
st.markdown(
    """
    <div class="hero">
        <div class="eyebrow">Explainable machine learning · Healthcare research</div>
        <h1>Chronic Kidney Disease Prediction</h1>
        <p>Explore model predictions, performance metrics and feature-level explanations in one workspace.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.warning(
    "Academic research prototype only. This application is not a medical diagnostic tool "
    "and must not be used to make diagnosis or treatment decisions."
)


# =========================================================
# 7. OVERVIEW PAGE
# =========================================================
if page == "🏠 Overview":
    section_heading(
        "WORKSPACE OVERVIEW",
        "Project at a glance",
        "A quick overview of the dataset, model workflow and available analysis tools.",
    )

    a, b, c, d = st.columns(4)
    with a:
        st.metric("Dataset records", "400", help="Records in the UCI CKD dataset used in this project.")
    with b:
        st.metric("Clinical features", "24")
    with c:
        st.metric("Algorithms", "3")
    with d:
        st.metric("Explainability", "SHAP")

    st.markdown("")
    left, right = st.columns([1.25, 1], gap="large")

    with left:
        st.markdown("### Project workflow")
        st.markdown(
            """
            <div class="info-card">
                <div style="display:flex;gap:13px;align-items:flex-start;margin-bottom:16px;">
                    <div style="background:#E8F5F5;color:#087E8B;border-radius:10px;padding:9px 12px;font-weight:800;">01</div>
                    <div><b>Clinical dataset</b><div class="small-muted">24 input features from the UCI CKD dataset.</div></div>
                </div>
                <div style="display:flex;gap:13px;align-items:flex-start;margin-bottom:16px;">
                    <div style="background:#E8F5F5;color:#087E8B;border-radius:10px;padding:9px 12px;font-weight:800;">02</div>
                    <div><b>Preprocessing</b><div class="small-muted">Imputation, encoding and feature preparation.</div></div>
                </div>
                <div style="display:flex;gap:13px;align-items:flex-start;margin-bottom:16px;">
                    <div style="background:#E8F5F5;color:#087E8B;border-radius:10px;padding:9px 12px;font-weight:800;">03</div>
                    <div><b>Machine learning</b><div class="small-muted">Logistic Regression, Decision Tree and Random Forest.</div></div>
                </div>
                <div style="display:flex;gap:13px;align-items:flex-start;">
                    <div style="background:#E8F5F5;color:#087E8B;border-radius:10px;padding:9px 12px;font-weight:800;">04</div>
                    <div><b>Explainability</b><div class="small-muted">SHAP-based interpretation of model behaviour.</div></div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with right:
        st.markdown("### Explore the workspace")
        st.markdown(
            """
            <div class="info-card" style="margin-bottom:12px;">
                <b>🧪 Prediction</b>
                <div class="small-muted">Enter sample clinical parameters and inspect the model output.</div>
            </div>
            <div class="info-card" style="margin-bottom:12px;">
                <b>📊 Model performance</b>
                <div class="small-muted">Compare evaluation metrics and review the confusion matrix.</div>
            </div>
            <div class="info-card">
                <b>🔎 SHAP explainability</b>
                <div class="small-muted">Explore which features influence the model output.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.caption("Use the navigation panel on the left to open each workspace section.")


# =========================================================
# 8. PREDICTION PAGE
# =========================================================
elif page == "🧪 Prediction":
    section_heading(
        "MODEL INFERENCE",
        "Clinical parameter input",
        "Enter a sample record. The application will pass the values through the saved preprocessing pipeline and model.",
    )

    with st.form("ckd_form"):
        st.markdown("#### 01 · Demographic and clinical measurements")
        col1, col2, col3 = st.columns(3)

        with col1:
            age = st.number_input("Age (years)", 1, 120, 45)
            bp = st.number_input("Blood pressure", 40, 250, 80)
            sg = st.selectbox("Specific gravity", [1.005, 1.010, 1.015, 1.020, 1.025])
            al = st.selectbox("Albumin", [0, 1, 2, 3, 4, 5])
            su = st.selectbox("Sugar", [0, 1, 2, 3, 4, 5])
            bgr = st.number_input("Blood glucose random", 0.0, 1000.0, 120.0)

        with col2:
            bu = st.number_input("Blood urea", 0.0, 500.0, 40.0)
            sc = st.number_input("Serum creatinine", 0.0, 100.0, 1.2)
            sod = st.number_input("Sodium", 0.0, 200.0, 140.0)
            pot = st.number_input("Potassium", 0.0, 20.0, 4.5)
            hemo = st.number_input("Hemoglobin", 0.0, 30.0, 13.0)
            pcv = st.number_input("Packed cell volume", 0.0, 100.0, 40.0)

        with col3:
            wbcc = st.number_input("White blood cell count", 0.0, 50000.0, 8000.0)
            rbcc = st.number_input("Red blood cell count", 0.0, 10.0, 5.0)
            rbc = st.selectbox("Red blood cells", ["normal", "abnormal"])
            pc = st.selectbox("Pus cells", ["normal", "abnormal"])
            pcc = st.selectbox("Pus cell clumps", ["notpresent", "present"])
            ba = st.selectbox("Bacteria", ["notpresent", "present"])

        st.markdown("---")
        st.markdown("#### 02 · Medical history and symptoms")
        col4, col5, col6 = st.columns(3)

        with col4:
            htn = st.selectbox("Hypertension", ["no", "yes"])
            dm = st.selectbox("Diabetes mellitus", ["no", "yes"])
            cad = st.selectbox("Coronary artery disease", ["no", "yes"])

        with col5:
            appet = st.selectbox("Appetite", ["good", "poor"])
            pe = st.selectbox("Pedal edema", ["no", "yes"])

        with col6:
            ane = st.selectbox("Anemia", ["no", "yes"])
            st.markdown(
                '<div class="small-muted" style="padding-top:8px;">Check that all entries match the units and categories expected by the source dataset.</div>',
                unsafe_allow_html=True,
            )

        submitted = st.form_submit_button("Generate model output", width="stretch")

    if submitted:
        input_data = pd.DataFrame([{
            "age": age, "bp": bp, "sg": sg, "al": al, "su": su,
            "rbc": rbc, "pc": pc, "pcc": pcc, "ba": ba,
            "bgr": bgr, "bu": bu, "sc": sc, "sod": sod, "pot": pot,
            "hemo": hemo, "pcv": pcv, "wbcc": wbcc, "rbcc": rbcc,
            "htn": htn, "dm": dm, "cad": cad, "appet": appet, "pe": pe, "ane": ane,
        }])

        try:
            processed_data = preprocessor.transform(input_data)
            prediction = model.predict(processed_data)[0]
            probabilities = model.predict_proba(processed_data)[0]
            ckd_probability = float(probabilities[1]) * 100

            st.markdown("---")
            section_heading("INFERENCE RESULT", "Model output")

            result_col, probability_col = st.columns([1.15, 1], gap="large")
            with result_col:
                label = "CKD class" if prediction == 1 else "Non-CKD class"
                result_class = "warning" if prediction == 1 else ""
                st.markdown(
                    f"""
                    <div class="result-card {result_class}">
                        <div class="result-label">Predicted class</div>
                        <div class="result-value">{label}</div>
                        <div class="small-muted">Output generated by the saved machine learning model.</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with probability_col:
                st.markdown(
                    f"""
                    <div class="result-card">
                        <div class="result-label">Model-estimated CKD probability</div>
                        <div class="result-value">{ckd_probability:.2f}%</div>
                        <div class="small-muted">This is a model probability, not a clinically validated risk estimate.</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                st.progress(min(max(ckd_probability / 100, 0.0), 1.0))

            st.info(
                "This output is for software demonstration and academic research only. "
                "It does not confirm or rule out a medical condition."
            )

            st.markdown("### Why did the model produce this output?")
            local_raw_values = explainer.shap_values(processed_data)
            local_values = get_class1_values(local_raw_values)[0]

            explanation_df = pd.DataFrame({
                "Feature": feature_names,
                "SHAP impact": local_values,
            })
            explanation_df["Absolute impact"] = explanation_df["SHAP impact"].abs()
            explanation_df = (
                explanation_df.sort_values("Absolute impact", ascending=False)
                .head(10)
                .sort_values("SHAP impact")
            )

            fig, ax = plt.subplots(figsize=(9, 4.8))
            ax.barh(explanation_df["Feature"], explanation_df["SHAP impact"])
            ax.axvline(0, color="#627D98", linewidth=0.9)
            ax.set_xlabel("SHAP impact on model output")
            ax.set_title("Top feature contributions for this sample", pad=12)
            ax.spines[["top", "right", "left"]].set_visible(False)
            ax.grid(axis="x", alpha=0.18)
            plt.tight_layout()
            st.pyplot(fig, width="stretch")
            plt.close(fig)

            st.caption(
                "Positive SHAP values push the model output towards CKD; negative values push it away. "
                "SHAP explains model behaviour and does not establish medical causation."
            )

            report = input_data.copy()
            report["Model Prediction"] = "CKD" if prediction == 1 else "Non-CKD"
            report["Model Estimated CKD Probability (%)"] = round(ckd_probability, 2)

            st.download_button(
                "⬇ Download prediction report",
                data=report.to_csv(index=False).encode("utf-8"),
                file_name="ckd_prediction_report.csv",
                mime="text/csv",
            )

        except Exception as error:
            st.error(f"Prediction or explanation error: {error}")


# =========================================================
# 9. MODEL PERFORMANCE PAGE
# =========================================================
elif page == "📊 Model Performance":
    section_heading(
        "EVALUATION",
        "Model performance",
        "Review the saved test-set comparison and the confusion matrix for the selected Random Forest model.",
    )

    results_path = "outputs/model_comparison.csv"
    cv_path = "outputs/cross_validation_results.csv"

    if os.path.exists(results_path):
        results = pd.read_csv(results_path)

        if "Accuracy" in results.columns:
            best_row = results.loc[results["Accuracy"].idxmax()]
            m1, m2, m3 = st.columns(3)
            with m1:
                st.metric("Models compared", len(results))
            with m2:
                st.metric("Highest test accuracy", f"{best_row['Accuracy']:.2%}")
            with m3:
                st.metric("Top test-set model", str(best_row.get("Model", "N/A")))

        st.markdown("### Test-set comparison")
        format_columns = {
            col: "{:.2%}" for col in
            ["Accuracy", "Precision", "Recall", "F1 Score", "ROC AUC"]
            if col in results.columns
        }
        st.dataframe(
            results.style.format(format_columns),
            width="stretch",
            hide_index=True,
        )

        if "Accuracy" in results.columns and "Model" in results.columns:
            st.markdown("### Accuracy comparison")
            fig, ax = plt.subplots(figsize=(9, 4))
            bars = ax.bar(
                results["Model"],
                results["Accuracy"] * 100,
                color=["#087E8B", "#5B8E9B", "#102A43"][:len(results)],
                width=0.58,
            )
            ax.set_ylabel("Accuracy (%)")
            ax.set_ylim(0, 105)
            ax.spines[["top", "right", "left"]].set_visible(False)
            ax.grid(axis="y", alpha=0.18)
            ax.bar_label(bars, fmt="%.1f%%", padding=4)
            plt.xticks(rotation=10, ha="right")
            plt.tight_layout()
            st.pyplot(fig, width="stretch")
            plt.close(fig)

        left, right = st.columns([1, 1], gap="large")
        with left:
            st.markdown("### Random Forest confusion matrix")
            predictions = model.predict(X_test_df.to_numpy())
            cm = confusion_matrix(y_test, predictions)
            fig, ax = plt.subplots(figsize=(5.2, 4.2))
            image = ax.imshow(cm, cmap="GnBu")
            ax.set_xticks([0, 1], labels=["Non-CKD", "CKD"])
            ax.set_yticks([0, 1], labels=["Non-CKD", "CKD"])
            ax.set_xlabel("Predicted label")
            ax.set_ylabel("Actual label")
            ax.set_title("Confusion matrix")
            for i in range(2):
                for j in range(2):
                    ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontweight="bold")
            fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
            plt.tight_layout()
            st.pyplot(fig, width="stretch")
            plt.close(fig)

        with right:
            st.markdown("### Metric guide")
            st.markdown(
                """
                <div class="info-card" style="margin-bottom:10px;">
                    <b>Accuracy</b><div class="small-muted">Overall proportion of correct predictions.</div>
                </div>
                <div class="info-card" style="margin-bottom:10px;">
                    <b>Precision</b><div class="small-muted">How many positive predictions were correct.</div>
                </div>
                <div class="info-card" style="margin-bottom:10px;">
                    <b>Recall</b><div class="small-muted">How many actual positive records were identified.</div>
                </div>
                <div class="info-card">
                    <b>F1-score</b><div class="small-muted">Harmonic mean of precision and recall.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        if os.path.exists(cv_path):
            st.markdown("### 5-fold cross-validation results")
            cv_results = pd.read_csv(cv_path)
            st.dataframe(cv_results, width="stretch", hide_index=True)

        st.caption(
            "Metrics describe performance on the available dataset. The dataset is small, "
            "and independent external validation is needed before any real-world interpretation."
        )
    else:
        st.error("Model comparison file was not found at outputs/model_comparison.csv.")


# =========================================================
# 10. SHAP EXPLAINABILITY PAGE
# =========================================================
elif page == "🔎 SHAP Explainability":
    section_heading(
        "MODEL INTERPRETABILITY",
        "Understand the model",
        "SHAP values describe how the trained model uses features when producing predictions.",
    )

    with st.spinner("Calculating SHAP feature importance..."):
        shap_values = get_global_shap_values()

    importance = np.mean(np.abs(shap_values), axis=0)
    importance_df = pd.DataFrame({
        "Feature": feature_names,
        "Mean absolute SHAP": importance,
    }).sort_values("Mean absolute SHAP", ascending=False)

    top_features = importance_df.head(10)
    col1, col2 = st.columns([1.05, 1], gap="large")

    with col1:
        st.markdown("### Top 10 influential features")
        st.dataframe(
            top_features.style.format({"Mean absolute SHAP": "{:.4f}"}),
            width="stretch",
            hide_index=True,
        )

    with col2:
        st.markdown("### Global feature importance")
        plot_data = top_features.sort_values("Mean absolute SHAP")
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.barh(plot_data["Feature"], plot_data["Mean absolute SHAP"], color="#087E8B")
        ax.set_xlabel("Mean absolute SHAP value")
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.grid(axis="x", alpha=0.18)
        plt.tight_layout()
        st.pyplot(fig, width="stretch")
        plt.close(fig)

    st.markdown("### SHAP summary plot")
    if os.path.exists("outputs/shap_summary.png"):
        st.image(
            "outputs/shap_summary.png",
            caption="SHAP beeswarm summary plot generated from the trained model.",
            width="stretch",
        )
    else:
        st.info("Run explain.py to generate outputs/shap_summary.png.")

    with st.expander("How to interpret SHAP"):
        st.markdown(
            """
            - Positive SHAP values push the model output towards the CKD class.
            - Negative SHAP values push the model output away from the CKD class.
            - Larger absolute SHAP values indicate a greater contribution to the model output.
            - SHAP describes model behaviour; it does not prove medical causation.
            """
        )


# =========================================================
# 11. ABOUT PROJECT PAGE
# =========================================================
elif page == "ℹ️ About Project":
    section_heading(
        "PROJECT INFORMATION",
        "About this research prototype",
        "Project scope, dataset information, algorithms and limitations.",
    )

    st.markdown(
        """
        <div class="info-card">
            <div class="section-kicker">PROJECT TITLE</div>
            <h3 style="margin-top:4px;">An Explainable Machine Learning Framework for Chronic Kidney Disease Prediction Using Clinical Parameters</h3>
            <p class="small-muted">An academic prototype combining supervised learning with SHAP-based model interpretation.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("### Objective")
    st.write(
        "To develop an academic machine learning prototype that classifies CKD and Non-CKD "
        "samples using clinical features and explains model outputs using SHAP."
    )

    st.markdown("### Dataset")
    d1, d2, d3, d4 = st.columns(4)
    d1.metric("Total records", "400")
    d2.metric("Input features", "24")
    d3.metric("CKD records", "250")
    d4.metric("Non-CKD records", "150")

    st.markdown("### Algorithms")
    alg1, alg2, alg3 = st.columns(3)
    with alg1:
        st.markdown('<div class="info-card"><b>Logistic Regression</b><div class="small-muted">Linear classification baseline.</div></div>', unsafe_allow_html=True)
    with alg2:
        st.markdown('<div class="info-card"><b>Decision Tree</b><div class="small-muted">Rule-based tree classifier.</div></div>', unsafe_allow_html=True)
    with alg3:
        st.markdown('<div class="info-card"><b>Random Forest</b><div class="small-muted">Ensemble tree classifier and current SHAP model.</div></div>', unsafe_allow_html=True)

    st.markdown("### Technology stack")
    st.write("Python · Pandas · NumPy · Scikit-learn · SHAP · Matplotlib · Streamlit")

    st.markdown("### Limitations")
    st.warning(
        "This project uses a small public dataset and has not been clinically validated. "
        "Its results may not generalize to other populations or clinical settings. "
        "It must not be used for diagnosis or treatment decisions."
    )


# =========================================================
# 12. FOOTER
# =========================================================
st.markdown(
    """
    <div class="footer">
        RenalAI · CKD Prediction Research Dashboard<br>
        Academic AIML project · Not intended for medical diagnosis
    </div>
    """,
    unsafe_allow_html=True,
)
