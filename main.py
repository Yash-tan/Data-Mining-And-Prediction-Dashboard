import streamlit as st
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score, confusion_matrix

# ================= TITLE =================
st.title("📊 Data Mining & Prediction Dashboard")

# ================= SIDEBAR =================
st.sidebar.header("Control Panel")

model_choice = st.sidebar.selectbox(
    "Select Model",
    ["Logistic Regression", "Decision Tree", "KNN"]
)

test_size = st.sidebar.slider("Test Size (%)", 10, 40, 20)

# ================= FILE UPLOAD =================
file = st.file_uploader("Upload Dataset (CSV)", type=["csv"])

if file is not None:
    data = pd.read_csv(file)

    st.subheader("Dataset Preview")
    st.dataframe(data)

    # Clean data
    data = data.dropna()
    data = pd.get_dummies(data)

    # ================= VISUALIZATION =================
    st.subheader("Data Visualization")

    col1, col2 = st.columns(2)

    column = col1.selectbox("Select Column", data.columns)
    col1.bar_chart(data[column].value_counts())
    col2.line_chart(data[column])

    # ================= ML =================
    st.subheader("Machine Learning")

    features = st.multiselect("Select Feature Columns", data.columns)
    target = st.selectbox("Select Target Column", data.columns)

    if features and target and target not in features:

        X = data[features]
        y = data[target]

        # Convert to binary if needed
        if len(y.unique()) > 2:
            y = (y > y.mean()).astype(int)

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size/100
        )

        # Model selection
        if model_choice == "Logistic Regression":
            model = LogisticRegression(max_iter=1000)
        elif model_choice == "Decision Tree":
            model = DecisionTreeClassifier()
        else:
            model = KNeighborsClassifier()

        model.fit(X_train, y_train)

        st.success(f"{model_choice} Model Trained Successfully!")

        y_pred = model.predict(X_test)

        # ================= METRICS =================
        st.subheader("Model Performance")

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)

        try:
            y_prob = model.predict_proba(X_test)[:, 1]
            roc = roc_auc_score(y_test, y_prob)
        except:
            roc = 0

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Accuracy", f"{acc:.2f}")
        col2.metric("Precision", f"{prec:.2f}")
        col3.metric("Recall", f"{rec:.2f}")
        col4.metric("ROC AUC", f"{roc:.2f}")

        # ================= CONFUSION MATRIX =================
        st.subheader("Confusion Matrix")
        st.write(confusion_matrix(y_test, y_pred))

        # ================= PREDICTION =================
        st.subheader("Make Prediction")

        input_data = []
        cols = st.columns(len(features))

        for i, col in enumerate(features):
            val = cols[i].number_input(col, value=float(X[col].mean()))
            input_data.append(val)

        if st.button("Predict"):
            result = model.predict([input_data])

            if result[0] == 1:
                st.success("Prediction: Pass / Positive")
            else:
                st.error("Prediction: Fail / Negative")

    else:
        st.warning("Please select valid feature and target columns")

else:
    st.info("Upload dataset to start")