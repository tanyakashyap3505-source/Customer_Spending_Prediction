
import streamlit as st
import pandas as pd
import joblib

# Load the trained ML model
model = joblib.load("customer_spending_model.pkl")

# Page configuration
st.set_page_config(
    page_title="Customer Spending Prediction",
    page_icon="🛍️",
    layout="centered"
)

# Application heading
st.title("🛍️ Customer Spending Prediction App")

st.write(
    "Enter customer details below to predict "
    "their expected total spending."
)

st.divider()

# Customer information form
with st.form("customer_form"):

    st.subheader("Customer Information")

    age = st.number_input(
        "Customer Age",
        min_value=18,
        max_value=120,
        value=30
    )

    income = st.number_input(
        "Annual Income",
        min_value=0.0,
        value=50000.0
    )

    education = st.selectbox(
        "Education",
        ["Graduation", "PhD", "Master", "Basic", "2n Cycle"]
    )

    marital_status = st.selectbox(
        "Marital Status",
        ["Married", "Together", "Single",
         "Divorced", "Widow", "Alone"]
    )

    st.subheader("Family Information")

    kidhome = st.number_input(
        "Children at Home",
        min_value=0,
        max_value=10,
        value=0
    )

    teenhome = st.number_input(
        "Teenagers at Home",
        min_value=0,
        max_value=10,
        value=0
    )

    st.subheader("Shopping Behaviour")

    recency = st.number_input(
        "Days Since Last Purchase",
        min_value=0,
        max_value=100,
        value=20
    )

    deals = st.number_input(
        "Number of Deal Purchases",
        min_value=0,
        value=2
    )

    web = st.number_input(
        "Number of Web Purchases",
        min_value=0,
        value=4
    )

    catalog = st.number_input(
        "Number of Catalog Purchases",
        min_value=0,
        value=2
    )

    store = st.number_input(
        "Number of Store Purchases",
        min_value=0,
        value=5
    )

    visits = st.number_input(
        "Website Visits Per Month",
        min_value=0,
        value=5
    )

    st.subheader("Marketing Campaign Information")

    cmp1 = st.selectbox("Accepted Campaign 1", [0, 1])
    cmp2 = st.selectbox("Accepted Campaign 2", [0, 1])
    cmp3 = st.selectbox("Accepted Campaign 3", [0, 1])
    cmp4 = st.selectbox("Accepted Campaign 4", [0, 1])
    cmp5 = st.selectbox("Accepted Campaign 5", [0, 1])

    complain = st.selectbox("Customer Complaint", [0, 1])
    response = st.selectbox("Accepted Last Campaign", [0, 1])

    # Submit button
    submitted = st.form_submit_button(
        "Predict Customer Spending"
    )

# Prediction
if submitted:

    input_data = pd.DataFrame([{
        'Age': age,
        'Income': income,
        'Education': education,
        'Marital_Status': marital_status,
        'Kidhome': kidhome,
        'Teenhome': teenhome,
        'Recency': recency,
        'NumDealsPurchases': deals,
        'NumWebPurchases': web,
        'NumCatalogPurchases': catalog,
        'NumStorePurchases': store,
        'NumWebVisitsMonth': visits,
        'AcceptedCmp1': cmp1,
        'AcceptedCmp2': cmp2,
        'AcceptedCmp3': cmp3,
        'AcceptedCmp4': cmp4,
        'AcceptedCmp5': cmp5,
        'Complain': complain,
        'Response': response
    }])

    # Predict spending
    prediction = model.predict(input_data)[0]

    st.success("Prediction Completed!")

    st.metric(
        label="Predicted Total Customer Spending",
        value=f"{prediction:,.2f}"
    )

    st.info(
        "This is an estimated prediction based on "
        "the trained Machine Learning model."
    )
