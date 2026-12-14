import streamlit as st
import pandas as pd
import joblib
import sklearn

st.set_page_config(page_title="Income Estimate", page_icon="💼", layout="wide")
print(f"Income model runtime: scikit-learn {sklearn.__version__}", flush=True)

# -------------------------------
# Load Saved Files
# -------------------------------

model = joblib.load('RF_income.pkl')
expected_columns = joblib.load('income_columns.pkl')

# -------------------------------
# App Title
# -------------------------------

st.markdown("""<style>
.block-container{max-width:1050px;padding-top:2rem;padding-bottom:3rem}
[data-testid="stAppViewContainer"]{background:radial-gradient(ellipse at 10% 0%,rgba(20,184,166,.12),transparent 38%)}
.eyebrow{color:#0f9f91;font-size:.76rem;font-weight:750;letter-spacing:.13em}
.hero{border:1px solid rgba(20,184,166,.23);border-radius:20px;padding:24px 28px;background:linear-gradient(120deg,rgba(20,184,166,.12),transparent);margin:10px 0 20px}
[data-testid="stButton"] button{border-radius:12px;min-height:3rem;font-weight:700}
</style>""",unsafe_allow_html=True)
st.markdown('<div class="eyebrow">INCOME ESTIMATE · EDUCATIONAL TOOL</div>',unsafe_allow_html=True)
st.title("Explore an income estimate")
st.markdown("Share a few details to see how the model classifies the profile.",unsafe_allow_html=True)
st.caption("A machine learning estimate based on the information entered. It is not a guarantee of actual income.")

# -------------------------------
# User Inputs
# -------------------------------

with st.form("income_profile"):
    st.subheader("Personal profile")
    left, right = st.columns(2)
    with left:
        age = st.slider("Age", 18, 100, 30)

        education_num = st.slider("Education level", 1, 16, 10, help="Use the numeric education level expected by this dataset.")

        sex = st.selectbox(
    "Sex",
    ["Male", "Female"]
)

        capital_gain = st.number_input(
    "Capital Gain",
    min_value=0,
    max_value=100000,
    value=0
)

        capital_loss = st.number_input(
    "Capital Loss",
    min_value=0,
    max_value=100000,
    value=0
)

        hours_per_week = st.number_input(
    "Hours per Week",
    min_value=1,
    max_value=100,
    value=40
)

    st.subheader("Work and household")
    left, right = st.columns(2)
    with left:
        workclass = st.selectbox(
    "Workclass",
    [
        "Private",
        "Self-emp-not-inc",
        "Self-emp-inc",
        "Federal-gov",
        "Local-gov",
        "State-gov",
        "Without-pay",
        "Never-worked"
    ]
)

        occupation = st.selectbox(
    "Occupation",
    [
        "Tech-support",
        "Craft-repair",
        "Other-service",
        "Sales",
        "Exec-managerial",
        "Prof-specialty",
        "Handlers-cleaners",
        "Machine-op-inspct",
        "Adm-clerical",
        "Farming-fishing",
        "Transport-moving",
        "Priv-house-serv",
        "Protective-serv",
        "Armed-Forces"
    ]
)

    with right:
        marital_status = st.selectbox(
    "Marital Status",
    [
        "Married-civ-spouse",
        "Divorced",
        "Never-married",
        "Separated",
        "Widowed",
        "Married-spouse-absent",
        "Married-AF-spouse"
    ]
)

# -------------------------------
# Prediction
# -------------------------------

    submitted = st.form_submit_button("Get income estimate", type="primary", use_container_width=True)

if submitted:

    # Create dataframe
    input_data = pd.DataFrame({
        'age': [age],
        'education.num': [education_num],
        'sex': [1 if sex == "Male" else 0],
        'capital.gain': [capital_gain],
        'capital.loss': [capital_loss],
        'hours.per.week': [hours_per_week],
        'workclass': [workclass],
        'occupation': [occupation],
        'marital.status': [marital_status]
    })

    # One-hot encoding
    input_data = pd.get_dummies(input_data)

    # Match training columns
    input_data = input_data.reindex(
        columns=expected_columns,
        fill_value=0
    )

    # Prediction
    prediction = model.predict(input_data)

    # Prediction probability
    probability = model.predict_proba(input_data)[0][1]

    # Output
    if prediction[0] == 1:
        st.success("The model estimates this profile in the **over $50K** income group.")
    else:
        st.info("The model estimates this profile in the **$50K or below** income group.")

    st.caption(f"Model score for the over $50K group: {probability:.1%}. This is a model estimate, not a guarantee.")

