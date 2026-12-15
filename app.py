

import streamlit as st
import pandas as pd
import numpy as np

from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import MinMaxScaler

from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, LSTM, Dense, Attention, GlobalAveragePooling1D

st.set_page_config(page_title="Time Series Forecasting")

st.title("Time Series Forecasting")
st.subheader("Airline Passenger Data Analysis")

url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/airline-passengers.csv"

df = pd.read_csv(url)
df['Month'] = pd.to_datetime(df['Month'])

st.write("Dataset Preview")
st.dataframe(df.head())
st.write("Total Records:", len(df))

df.set_index('Month', inplace=True)
st.line_chart(df['Passengers'])

st.subheader("Select Forecasting Model")

model_name = st.selectbox(
    "Choose Model",
    ["ARIMA", "SARIMA", "LSTM + Attention"]
)

if st.button("Run Forecast"):

    train = df['Passengers'][:-12]
    test = df['Passengers'][-12:]

    if model_name == "ARIMA":

        model = ARIMA(train, order=(2, 1, 2))
        fitted_model = model.fit()
        forecast = fitted_model.forecast(steps=12)

    elif model_name == "SARIMA":

        model = SARIMAX(
            train,
            order=(1, 1, 1),
            seasonal_order=(1, 1, 1, 12)
        )
        fitted_model = model.fit(disp=False)
        forecast = fitted_model.forecast(steps=12)

    else:

        scaler = MinMaxScaler()
        train_scaled = scaler.fit_transform(
            train.values.reshape(-1, 1)
        )

        X, y = [], []

        for i in range(12, len(train_scaled)):
            X.append(train_scaled[i-12:i])
            y.append(train_scaled[i])

        X = np.array(X)
        y = np.array(y)

        inputs = Input(shape=(12, 1))
        x = LSTM(64, return_sequences=True)(inputs)
        x = Attention()([x, x])
        x = GlobalAveragePooling1D()(x)
        x = Dense(32, activation='relu')(x)
        outputs = Dense(1)(x)

        lstm_model = Model(inputs, outputs)
        lstm_model.compile(optimizer='adam', loss='mse')

        with st.spinner("Training LSTM model..."):
            lstm_model.fit(
                X, y, epochs=50,
                batch_size=8, verbose=0,
                shuffle=False
            )

        last_data = train_scaled[-12:].reshape(1, 12, 1)
        predictions = []

        for i in range(12):
            pred = lstm_model.predict(last_data, verbose=0)
            predictions.append(pred[0, 0])

            last_data = np.append(
                last_data[:, 1:, :],
                pred.reshape(1, 1, 1),
                axis=1
            )

        forecast = scaler.inverse_transform(
            np.array(predictions).reshape(-1, 1)
        ).flatten()

    forecast = np.array(forecast).flatten()

    result = pd.DataFrame({
        "Actual": test.values,
        "Forecast": forecast
    }, index=test.index)

    st.subheader(model_name + " Forecast")
    st.line_chart(result)

    mae = mean_absolute_error(test, forecast)
    rmse = np.sqrt(mean_squared_error(test, forecast))

    st.subheader("Model Evaluation")
    st.write("MAE:", round(mae, 2))
    st.write("RMSE:", round(rmse, 2))

    st.success("Forecast completed successfully!")
