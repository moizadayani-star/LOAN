from pathlib import Path
import json
import joblib
import pandas as pd
import streamlit as st
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.neural_network import MLPClassifier

DATA_PATH = Path(__file__).resolve().parent / "loan.csv"
MODEL_PATH = Path(__file__).resolve().parent / "best_loan_model.joblib"
METRICS_PATH = Path(__file__).resolve().parent / "model_metrics.json"

TARGET_COLUMN = "Loan Approved"


def prepare_data(path: Path) -> tuple[pd.DataFrame, pd.Series]:
    df = pd.read_csv(path)
    df = df.copy()
    df["Dependents"] = df["Dependents"].replace({"3+": 3}).astype(int)
    for col in ["Gender", "Married", "Education", "Self Employed", "Property Area", "Home Ownership", "Loan Purpose"]:
        df[col] = df[col].astype(str)
    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN]
    return X, y


def build_preprocessor() -> ColumnTransformer:
    numeric_features = [
        "Age",
        "Applicant Income($)",
        "Coapplicant Income($)",
        "Loan Amount($000)",
        "Loan Term(months)",
        "Credit History",
        "Credit Score",
        "Employment Years",
        "Existing Loans",
        "Dependents",
    ]
    categorical_features = [
        "Gender",
        "Married",
        "Education",
        "Self Employed",
        "Property Area",
        "Home Ownership",
        "Loan Purpose",
    ]

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )


def train_models() -> tuple[dict[str, float], object]:
    X, y = prepare_data(DATA_PATH)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    preprocessor = build_preprocessor()
    X_train_tf = preprocessor.fit_transform(X_train)
    X_test_tf = preprocessor.transform(X_test)

    models = [
        ("MLP", MLPClassifier(hidden_layer_sizes=(128, 64), activation="relu", solver="adam", max_iter=600, random_state=42, early_stopping=True)),
        ("HistGradientBoosting", HistGradientBoostingClassifier(random_state=42, learning_rate=0.08, max_depth=5, max_iter=250)),
        ("GradientBoosting", GradientBoostingClassifier(random_state=42)),
        ("RandomForest", RandomForestClassifier(n_estimators=500, random_state=42, n_jobs=-1)),
        ("ExtraTrees", ExtraTreesClassifier(n_estimators=500, random_state=42, n_jobs=-1)),
    ]

    metrics: dict[str, float] = {}
    best_model = None
    best_name = ""
    best_score = -1.0

    for name, model in models:
        model.fit(X_train_tf, y_train)
        predictions = model.predict(X_test_tf)
        score = accuracy_score(y_test, predictions)
        metrics[name] = round(float(score), 4)
        if score > best_score:
            best_model = model
            best_name = name
            best_score = score

    metrics["Best Model"] = round(float(best_score), 4)
    metrics["Best Model Name"] = best_name
    payload = {"preprocessor": preprocessor, "model": best_model, "model_name": best_name}
    joblib.dump(payload, MODEL_PATH)
    with METRICS_PATH.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    return metrics, (preprocessor, best_model, best_name)


def load_or_train_model() -> tuple[dict[str, float], object]:
    if MODEL_PATH.exists() and METRICS_PATH.exists():
        try:
            with METRICS_PATH.open("r", encoding="utf-8") as f:
                metrics = json.load(f)
            payload = joblib.load(MODEL_PATH)
            if isinstance(payload, dict):
                preprocessor = payload.get("preprocessor")
                model = payload.get("model")
                model_name = payload.get("model_name", "Model")
            else:
                preprocessor, model = payload
                model_name = "Model"
            return metrics, (preprocessor, model, model_name)
        except Exception:
            pass
    return train_models()


st.set_page_config(page_title="Loan Approval Predictor", page_icon="💳", layout="centered")

st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(135deg, #f8f3ff 0%, #eef7ff 45%, #fef7ea 100%);
        color: #2e2a3b;
    }
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }
    h1 {
        color: #5a4a8a;
        font-weight: 700;
        letter-spacing: -0.02em;
    }
    .stAlert, .stDataFrame, .stSelectbox, .stSlider, .stTextInput, .stFormSubmitButton button {
        border-radius: 14px;
    }
    div[data-testid="stMetric"] {
        background: rgba(255,255,255,0.8);
        border: 1px solid #e3d8ff;
        border-radius: 14px;
        padding: 0.8rem 1rem;
        box-shadow: 0 4px 16px rgba(90,74,138,0.08);
    }
    .stButton > button {
        background: linear-gradient(90deg, #7c6bbf 0%, #4f8fc4 100%);
        color: white;
        border: none;
        border-radius: 999px;
        padding: 0.5rem 1.2rem;
    }
    .stButton > button:hover {
        opacity: 0.95;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div style="background: linear-gradient(90deg, #f4ebff 0%, #eef7ff 100%); padding: 1.3rem 1.5rem; border-radius: 20px; border: 1px solid #e2d8ff; margin-bottom: 1rem;">
        <h1 style="margin:0; color:#5a4a8a;">Loan Approval Prediction</h1>
        <p style="margin:0.35rem 0 0 0; color:#6b6780;">Fill in the applicant details below to estimate whether the loan is likely to be approved.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

metrics, model = load_or_train_model()
preprocessor, nn_model, model_name = model

metrics_df = pd.DataFrame(
    {"Model": list(metrics.keys()), "Accuracy": list(metrics.values())}
).sort_values("Accuracy", ascending=False)

st.subheader("Model Accuracy Comparison")
st.dataframe(metrics_df, use_container_width=True)

st.markdown(f"**Best model:** {model_name} / accuracy {metrics.get('Best Model', 0):.4f}")

st.subheader("Enter Applicant Details")
with st.form("loan_form"):
    gender = st.selectbox("Gender", ["Female", "Male"])
    married = st.selectbox("Married", ["No", "Yes"])
    dependents = st.slider("Dependents", 0, 3, 0)
    education = st.selectbox("Education", ["Graduate", "Not Graduate"])
    self_employed = st.selectbox("Self Employed", ["No", "Yes"])
    property_area = st.selectbox("Property Area", ["Rural", "Semiurban", "Urban"])
    home_ownership = st.selectbox("Home Ownership", ["Own", "Mortgage", "Rent"])
    loan_purpose = st.selectbox(
        "Loan Purpose",
        ["Home", "Education", "Car", "Personal", "Business", "Debt Consolidation"],
    )
    age = st.slider("Age", 18, 80, 35)
    applicant_income = st.slider("Applicant Income($)", 0, 200000, 5000)
    coapplicant_income = st.slider("Coapplicant Income($)", 0, 100000, 1000)
    loan_amount = st.slider("Loan Amount($000)", 10, 1000, 150)
    loan_term = st.slider("Loan Term(months)", 60, 480, 360)
    credit_history = st.selectbox("Credit History", [0, 1])
    credit_score = st.slider("Credit Score", 300, 850, 650)
    employment_years = st.slider("Employment Years", 0, 40, 5)
    existing_loans = st.slider("Existing Loans", 0, 10, 1)

    submitted = st.form_submit_button("Predict Approval")

if submitted:
    input_df = pd.DataFrame(
        [
            {
                "Gender": gender,
                "Married": married,
                "Dependents": dependents,
                "Education": education,
                "Self Employed": self_employed,
                "Property Area": property_area,
                "Home Ownership": home_ownership,
                "Loan Purpose": loan_purpose,
                "Age": age,
                "Applicant Income($)": applicant_income,
                "Coapplicant Income($)": coapplicant_income,
                "Loan Amount($000)": loan_amount,
                "Loan Term(months)": loan_term,
                "Credit History": credit_history,
                "Credit Score": credit_score,
                "Employment Years": employment_years,
                "Existing Loans": existing_loans,
            }
        ]
    )
    preprocessor, nn_model, _ = model
    transformed = preprocessor.transform(input_df)
    probability = float(nn_model.predict_proba(transformed)[0][1])
    prediction = int(probability >= 0.5)

    status = "Approved" if prediction == 1 else "Rejected"
    if prediction == 1:
        st.success(f"Prediction: {status}")
    else:
        st.error(f"Prediction: {status}")

    st.metric("Approval Probability", f"{probability * 100:.1f}%")

    if credit_history == 0:
        st.warning("Credit history is negative, which strongly reduces approval chances.")
    if credit_score < 650:
        st.info("Credit score below 650 is a risk factor for approval.")
    if loan_amount > applicant_income * 0.8:
        st.info("Loan amount is high relative to income; consider lowering it or increasing income.")
