import pandas as pd
import streamlit as st

from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


FEATURES = [
    "CreditScore",
    "Geography",
    "Gender",
    "Age",
    "Tenure",
    "Balance",
    "NumOfProducts",
    "HasCrCard",
    "IsActiveMember",
    "EstimatedSalary",
]
NUMERIC_FEATURES = [
    "CreditScore",
    "Age",
    "Tenure",
    "Balance",
    "NumOfProducts",
    "HasCrCard",
    "IsActiveMember",
    "EstimatedSalary",
]
CATEGORICAL_FEATURES = ["Geography", "Gender"]


st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="🏦",
    layout="centered",
)


@st.cache_data
def load_data():
    data = pd.read_csv("churn_clean_Data.csv")
    required_columns = FEATURES + ["Exited"]
    missing_columns = sorted(set(required_columns) - set(data.columns))
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {', '.join(missing_columns)}")
    return data[required_columns].dropna()


def build_model():
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL_FEATURES,
            ),
        ]
    )
    return Pipeline(
        steps=[
            ("preprocessing", preprocessor),
            (
                "model",
                LogisticRegression(class_weight="balanced", max_iter=1000),
            ),
        ]
    )


@st.cache_resource
def train_model(data):
    X = data[FEATURES]
    y = data["Exited"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    # Evaluate on a held-out split, then fit the app model on all available data.
    validation_model = build_model()
    validation_model.fit(X_train, y_train)
    test_predictions = validation_model.predict(X_test)

    metrics = {
        "balanced_accuracy": balanced_accuracy_score(y_test, test_predictions),
        "churn_precision": precision_score(y_test, test_predictions, zero_division=0),
        "churn_recall": recall_score(y_test, test_predictions, zero_division=0),
    }

    final_model = build_model()
    final_model.fit(X, y)
    return final_model, metrics


data = load_data()
model, validation_metrics = train_model(data)

st.title("🏦 Customer Churn Prediction")
st.write("Enter customer information to get a churn classification.")
st.caption(
    "This model returns a class prediction. Its scores are not calibrated "
    "probabilities of churn."
)

with st.expander("How the model was checked"):
    st.write("Metrics below come from a stratified 20% holdout split.")
    st.metric("Balanced accuracy", f"{validation_metrics['balanced_accuracy']:.1%}")
    st.metric("Churn precision", f"{validation_metrics['churn_precision']:.1%}")
    st.metric("Churn recall", f"{validation_metrics['churn_recall']:.1%}")

st.divider()
st.subheader("👤 Customer Information")

col1, col2 = st.columns(2)

with col1:
    credit_score = st.number_input(
        "Credit Score", min_value=300, max_value=900, value=650, step=1
    )
    geography = st.selectbox("Geography", ["France", "Spain", "Germany"])
    gender = st.selectbox("Gender", ["Female", "Male"])
    age = st.number_input("Age", min_value=18, max_value=100, value=40, step=1)
    tenure = st.number_input("Tenure", min_value=0, max_value=10, value=5, step=1)

with col2:
    balance = st.number_input(
        "Balance", min_value=0.0, value=50000.0, step=1000.0
    )
    num_products = st.number_input(
        "Number of Products", min_value=1, max_value=4, value=1, step=1
    )
    has_credit_card = st.selectbox("Has Credit Card", [0, 1], format_func=lambda x: "Yes" if x else "No")
    is_active_member = st.selectbox(
        "Active Member", [0, 1], format_func=lambda x: "Yes" if x else "No"
    )
    estimated_salary = st.number_input(
        "Estimated Salary", min_value=0.0, value=100000.0, step=1000.0
    )

if st.button("🔮 Predict Churn", use_container_width=True):
    customer = pd.DataFrame(
        [
            {
                "CreditScore": credit_score,
                "Geography": geography,
                "Gender": gender,
                "Age": age,
                "Tenure": tenure,
                "Balance": balance,
                "NumOfProducts": num_products,
                "HasCrCard": has_credit_card,
                "IsActiveMember": is_active_member,
                "EstimatedSalary": estimated_salary,
            }
        ],
        columns=FEATURES,
    )

    prediction = int(model.predict(customer)[0])
    st.divider()
    st.subheader("📊 Prediction Result")
    if prediction == 1:
        st.error("⚠️ Model predicts this customer may churn.")
    else:
        st.success("✅ Model predicts this customer will stay.")
