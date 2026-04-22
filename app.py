import streamlit as st
import pandas as pd
import pickle
import plotly.express as px
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc

# Load model
model = pickle.load(open("model.pkl", "rb"))

st.set_page_config(page_title="Fraud Detection Dashboard", layout="wide")

# ---------------------------
# 🎨 Neon CSS
# ---------------------------
st.markdown("""
<style>
body {
    background-color: #0f172a;
    color: white;
}
h1, h2, h3 {
    color: #00ffff;
}
</style>
""", unsafe_allow_html=True)

st.title("💳 Credit Card Fraud Detection System")

# Upload CSV
uploaded_file = st.file_uploader("Upload Transaction CSV", type=["csv"])

if uploaded_file is not None:

    data = pd.read_csv(uploaded_file)
    original_data = data.copy()

    st.subheader("📄 Raw Data")
    st.dataframe(data.head())

    # Handle Class column
    if "Class" in data.columns:
        y_true = original_data["Class"]
        data = data.drop("Class", axis=1)
    else:
        y_true = None

    # Predictions
    prediction = model.predict(data)
    probability = model.predict_proba(data)[:, 1]

    original_data["Prediction"] = prediction
    original_data["Fraud Probability"] = probability

    st.subheader("🔍 Prediction Results")
    st.dataframe(original_data.head())

    # -------------------------
    # 📊 Metrics
    # -------------------------
    fraud_count = sum(prediction)
    normal_count = len(prediction) - fraud_count

    col1, col2 = st.columns(2)
    col1.metric("🚨 Fraud Transactions", fraud_count)
    col2.metric("✅ Normal Transactions", normal_count)

    # -------------------------
    # 📊 Plotly Bar Chart (Neon)
    # -------------------------
    st.subheader("📊 Fraud vs Normal")

    chart_df = pd.DataFrame({
        "Type": ["Fraud", "Normal"],
        "Count": [fraud_count, normal_count]
    })

    fig = px.bar(
        chart_df,
        x="Type",
        y="Count",
        color="Type",
        color_discrete_sequence=["#ff073a", "#00ffff"]
    )

    fig.update_layout(
        plot_bgcolor="#0f172a",
        paper_bgcolor="#0f172a",
        font_color="#00ffff"
    )

    st.plotly_chart(fig, use_container_width=True)

    # -------------------------
    # 📈 MODEL EVALUATION
    # -------------------------
    if y_true is not None:

        st.subheader("📈 Model Evaluation")

        # Confusion Matrix (Plotly)
        st.write("### Confusion Matrix")

        cm = confusion_matrix(y_true, prediction)

        fig_cm = px.imshow(
            cm,
            text_auto=True,
            color_continuous_scale="Blues"
        )

        fig_cm.update_layout(
            plot_bgcolor="#0f172a",
            paper_bgcolor="#0f172a",
            font_color="#00ffff"
        )

        st.plotly_chart(fig_cm, use_container_width=True)

        # Classification Report
        st.write("### Classification Report")
        report = classification_report(y_true, prediction)
        st.text(report)

        # ROC Curve
        st.write("### ROC Curve")

        fpr, tpr, _ = roc_curve(y_true, probability)
        roc_auc = auc(fpr, tpr)

        roc_df = pd.DataFrame({
            "False Positive Rate": fpr,
            "True Positive Rate": tpr
        })

        fig_roc = px.line(
            roc_df,
            x="False Positive Rate",
            y="True Positive Rate",
            title=f"ROC Curve (AUC = {roc_auc:.2f})"
        )

        fig_roc.update_layout(
            plot_bgcolor="#0f172a",
            paper_bgcolor="#0f172a",
            font_color="#00ffff"
        )

        st.plotly_chart(fig_roc, use_container_width=True)