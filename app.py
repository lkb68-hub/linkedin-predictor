import streamlit as st
import pandas as pd
import joblib
import numpy as np

# --------------------------------------------------
# Page config & styling
# --------------------------------------------------
st.set_page_config(
    page_title="LinkedIn User Predictor",
    page_icon="🔗",
    layout="centered"
)

st.markdown(
    """
    <style>
        .main {
            background-color: #f9f5ff;
        }
        .stButton>button {
            background-color: #7749f8;
            color: white;
            border-radius: 999px;
            border: none;
            padding: 0.4rem 1.2rem;
        }
        .stButton>button:hover {
            background-color: #5b35d6;
            color: white;
        }
    </style>
    """,
    unsafe_allow_html=True
)

# --------------------------------------------------
# Value → label dictionaries from the codebook
# --------------------------------------------------
income_labels = {
    1: "Less than $10,000",
    2: "$10,000 to under $20,000",
    3: "$20,000 to under $30,000",
    4: "$30,000 to under $40,000",
    5: "$40,000 to under $50,000",
    6: "$50,000 to under $75,000",
    7: "$75,000 to under $100,000",
    8: "$100,000 to under $150,000",
    9: "$150,000 or more"
}

education_labels = {
    1: "Less than high school",
    2: "High school incomplete",
    3: "High school graduate / GED",
    4: "Some college, no degree",
    5: "Two-year associate degree",
    6: "Four-year bachelor’s degree",
    7: "Some grad / professional school",
    8: "Postgraduate / professional degree"
}

feature_names = ["income", "education", "parent", "married", "female", "age"]

# --------------------------------------------------
# Load trained model & compute feature importances
# --------------------------------------------------
model = joblib.load("linkedin_model.joblib")

coefs = model.coef_[0]
importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Coefficient": coefs,
    "Importance": np.abs(coefs)
}).sort_values("Importance", ascending=False)

# --------------------------------------------------
# Title & description (card)
# --------------------------------------------------
with st.container(border=True):
    st.title("🔗 LinkedIn User Predictor")
    st.write(
        "Use this app to estimate whether a person is likely to use LinkedIn "
        "based on their income, education, family status, gender, and age."
    )

# --------------------------------------------------
# Sidebar: mode + inputs
# --------------------------------------------------
mode = st.sidebar.radio(
    "Prediction mode",
    ["Single person", "Compare two people"]
)

# ---- SINGLE PERSON MODE ----------------------------------------------
if mode == "Single person":
    st.sidebar.header("Input demographics")

    income = st.sidebar.selectbox(
        "Household income",
        options=list(income_labels.keys()),
        format_func=lambda x: income_labels[x]
    )

    education = st.sidebar.selectbox(
        "Highest level of education completed",
        options=list(education_labels.keys()),
        format_func=lambda x: education_labels[x]
    )

    parent = st.sidebar.selectbox(
        "Are you a parent of a child under 18 living in your home?",
        options=[0, 1],
        format_func=lambda x: "Yes" if x == 1 else "No"
    )

    married = st.sidebar.selectbox(
        "Are you currently married?",
        options=[0, 1],
        format_func=lambda x: "Married" if x == 1 else "Not married"
    )

    female = st.sidebar.selectbox(
        "What is your gender?",
        options=[0, 1],
        format_func=lambda x: "Female" if x == 1 else "Male / other"
    )

    age = st.sidebar.slider("Age", min_value=18, max_value=90, value=40)

    if st.button("Predict"):
        data = pd.DataFrame(
            [[income, education, parent, married, female, age]],
            columns=feature_names
        )

        probability = model.predict_proba(data)[0][1]
        prediction = model.predict(data)[0]
        label = "LinkedIn User" if prediction == 1 else "Non-user"

        # Prediction card
        with st.container(border=True):
            st.subheader("Prediction Results")

            st.metric("Probability of LinkedIn use", f"{probability:.1%}")
            st.progress(int(probability * 100))

            st.write(f"**Predicted class:** {label}")

            with st.expander("See input details"):
                st.write(
                    {
                        "Household income": income_labels[income],
                        "Education": education_labels[education],
                        "Parent": "Yes" if parent == 1 else "No",
                        "Married": "Married" if married == 1 else "Not married",
                        "Female": "Female" if female == 1 else "Male / other",
                        "Age": age,
                    }
                )

        # Feature importance card
        with st.container(border=True):
            st.subheader("Model feature importance")
            st.write(
                "The bars below show the relative strength of each feature in the "
                "logistic regression model (absolute value of the coefficient). "
                "Larger bars indicate a stronger relationship with LinkedIn use, "
                "holding other variables constant."
            )

            st.bar_chart(importance_df.set_index("Feature")["Importance"])

            st.write("Detailed coefficients (sign shows direction of effect):")
            st.dataframe(
                importance_df[["Feature", "Coefficient"]]
                .rename(columns={"Coefficient": "Logistic coefficient"})
                .reset_index(drop=True)
            )

# ---- COMPARE TWO PEOPLE MODE -----------------------------------------
else:
    st.sidebar.header("Person A demographics")

    income_a = st.sidebar.selectbox(
        "Household income (A)",
        options=list(income_labels.keys()),
        format_func=lambda x: income_labels[x],
        key="income_a"
    )

    education_a = st.sidebar.selectbox(
        "Highest education (A)",
        options=list(education_labels.keys()),
        format_func=lambda x: education_labels[x],
        key="education_a"
    )

    parent_a = st.sidebar.selectbox(
        "Parent? (A)",
        options=[0, 1],
        format_func=lambda x: "Yes" if x == 1 else "No",
        key="parent_a"
    )

    married_a = st.sidebar.selectbox(
        "Married? (A)",
        options=[0, 1],
        format_func=lambda x: "Married" if x == 1 else "Not married",
        key="married_a"
    )

    female_a = st.sidebar.selectbox(
        "Gender (A)",
        options=[0, 1],
        format_func=lambda x: "Female" if x == 1 else "Male / other",
        key="female_a"
    )

    age_a = st.sidebar.slider("Age (A)", min_value=18, max_value=90, value=35, key="age_a")

    st.sidebar.header("Person B demographics")

    income_b = st.sidebar.selectbox(
        "Household income (B)",
        options=list(income_labels.keys()),
        format_func=lambda x: income_labels[x],
        key="income_b"
    )

    education_b = st.sidebar.selectbox(
        "Highest education (B)",
        options=list(education_labels.keys()),
        format_func=lambda x: education_labels[x],
        key="education_b"
    )

    parent_b = st.sidebar.selectbox(
        "Parent? (B)",
        options=[0, 1],
        format_func=lambda x: "Yes" if x == 1 else "No",
        key="parent_b"
    )

    married_b = st.sidebar.selectbox(
        "Married? (B)",
        options=[0, 1],
        format_func=lambda x: "Married" if x == 1 else "Not married",
        key="married_b"
    )

    female_b = st.sidebar.selectbox(
        "Gender (B)",
        options=[0, 1],
        format_func=lambda x: "Female" if x == 1 else "Male / other",
        key="female_b"
    )

    age_b = st.sidebar.slider("Age (B)", min_value=18, max_value=90, value=40, key="age_b")

    if st.button("Predict for both"):
        data_a = pd.DataFrame(
            [[income_a, education_a, parent_a, married_a, female_a, age_a]],
            columns=feature_names
        )
        data_b = pd.DataFrame(
            [[income_b, education_b, parent_b, married_b, female_b, age_b]],
            columns=feature_names
        )

        prob_a = model.predict_proba(data_a)[0][1]
        prob_b = model.predict_proba(data_b)[0][1]

        pred_a = model.predict(data_a)[0]
        pred_b = model.predict(data_b)[0]

        label_a = "LinkedIn User" if pred_a == 1 else "Non-user"
        label_b = "LinkedIn User" if pred_b == 1 else "Non-user"

        diff = prob_a - prob_b

        # Comparison card
        with st.container(border=True):
            st.subheader("Comparison Results")

            col1, col2 = st.columns(2)
            with col1:
                st.metric("Person A probability", f"{prob_a:.1%}")
                st.write(f"**Class A:** {label_a}")
            with col2:
                st.metric("Person B probability", f"{prob_b:.1%}")
                st.write(f"**Class B:** {label_b}")

            st.write(
                f"**Difference (A − B):** {diff:+.1%} "
                "(positive values mean Person A is more likely to use LinkedIn)."
            )

            with st.expander("See input details for A and B"):
                st.write("**Person A**")
                st.write(
                    {
                        "Household income": income_labels[income_a],
                        "Education": education_labels[education_a],
                        "Parent": "Yes" if parent_a == 1 else "No",
                        "Married": "Married" if married_a == 1 else "Not married",
                        "Female": "Female" if female_a == 1 else "Male / other",
                        "Age": age_a,
                    }
                )
                st.write("---")
                st.write("**Person B**")
                st.write(
                    {
                        "Household income": income_labels[income_b],
                        "Education": education_labels[education_b],
                        "Parent": "Yes" if parent_b == 1 else "No",
                        "Married": "Married" if married_b == 1 else "Not married",
                        "Female": "Female" if female_b == 1 else "Male / other",
                        "Age": age_b,
                    }
                )

        # Feature importance card (still useful in compare mode)
        with st.container(border=True):
            st.subheader("Model feature importance")

            st.write(
                "The bars below show the relative strength of each feature in the "
                "logistic regression model (absolute value of the coefficient). "
                "Larger bars indicate a stronger relationship with LinkedIn use, "
                "holding other variables constant."
            )

            st.bar_chart(importance_df.set_index("Feature")["Importance"])

            st.write("Detailed coefficients (sign shows direction of effect):")
            st.dataframe(
                importance_df[["Feature", "Coefficient"]]
                .rename(columns={"Coefficient": "Logistic coefficient"})
                .reset_index(drop=True)
            )
