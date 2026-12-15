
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

    if model_name == "ARIMA":

        train = df['Passengers'][:-12]
        test = df['Passengers'][-12:]

        model = ARIMA(train, order=(2, 1, 2))
        model_fit = model.fit()

        forecast = model_fit.forecast(steps=12)

        st.subheader("ARIMA Forecast")
        st.line_chart(pd.DataFrame({
            "Actual": test,
            "Forecast": forecast
        }))

    else:
        st.info("This model will be connected in the next step.")

from statsmodels.tsa.arima.model import ARIMA