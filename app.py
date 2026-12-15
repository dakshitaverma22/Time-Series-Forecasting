
import streamlit as st
import pandas as pd

st.set_page_config(page_title="Time Series Forecasting")

st.title("Time Series Forecasting")
st.subheader("Airline Passenger Data Analysis")

url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/airline-passengers.csv"

df = pd.read_csv(url)
df['Month'] = pd.to_datetime(df['Month'])

st.write("Dataset Preview")
st.dataframe(df.head())

st.write("Total Records:", len(df))

st.line_chart(df.set_index('Month')['Passengers'])

st.subheader("Select Forecasting Model")

model_name = st.selectbox(
    "Choose Model",
    ["ARIMA", "SARIMA", "LSTM + Attention"]
)

st.write("Selected Model:", model_name)

if st.button("Run Forecast"):
    st.success(model_name + " model selected successfully!")
