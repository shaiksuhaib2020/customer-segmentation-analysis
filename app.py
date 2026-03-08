import  streamlit as  st
import pandas as pd
import numpy as np
import  joblib as  jb

model  = jb.load("kmeans_model.pkl")
scaler = jb.load("scaler.pkl")

st.title("Customer Segmentation App")
st.write("Enter Customer Details to predict the segmentation")
 
# Sidebar inputs
st.sidebar.header("Customer Information")

age = st.sidebar.number_input("Age", min_value=18, max_value=100)
income = st.sidebar.number_input("Income",min_value=0)
spending = st.sidebar.number_input("Total Spending",min_value=0)
web_visits = st.sidebar.number_input("Web Visits Per Month", min_value=0)
store = st.sidebar.number_input("Store Purchases",min_value=0)
web = st.sidebar.number_input("Web Purchases",min_value=0)
recency = st.sidebar.number_input("Recency(Days since last purchase)", min_value=0)

# Prediction
if st.sidebar.button("Predict Segment"):

    data = np.array([[age,income,spending,web_visits,store,web,recency]])

    data_scaled = scaler.transform(data)

    cluster = model.predict(data_scaled)

    st.subheader("Prediction Result")
    cluster_names = {
0: "Premium Customers",
1: "Budget Customers",
2: "Regular Customers",
3: "Dormant High-Income Customers",
4: "Potential Loyal Customers"
}
    segment = cluster_names[cluster[0]]

    st.success(f"Customer Segment: {segment}")

