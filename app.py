


import streamlit as st
import pandas as pd
import numpy as np
import warnings

from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX

from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import MinMaxScaler

from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Input, LSTM, Dense, Attention, GlobalAveragePooling1D
)
from tensorflow.keras.backend import clear_session

warnings.filterwarnings("ignore")

# ---------------------------------
# PAGE SETTINGS
# ---------------------------------

st.set_page_config(
    page_title="Time Series Forecasting",
    page_icon="📊",
    layout="wide"
)

st.title("Time Series Forecasting")
st.subheader(
    "Comparative Analysis Using ARIMA, SARIMA and LSTM with Attention"
)

st.write(
    "This project compares three forecasting models "
    "using the Airline Passengers dataset."
)

# ---------------------------------
# LOAD DATASET
# ---------------------------------

@st.cache_data
def load_data():

    url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/airline-passengers.csv"

    data = pd.read_csv(url)

    data["Month"] = pd.to_datetime(data["Month"])

    data.set_index("Month", inplace=True)

    return data


try:
    df = load_data()

except Exception as e:
    st.error("Dataset could not be loaded. Please check your internet connection.")
    st.stop()


# ---------------------------------
# DATASET INFORMATION
# ---------------------------------

st.header("1. Dataset Information")

col1, col2, col3 = st.columns(3)

col1.metric("Total Records", len(df))
col2.metric("Starting Year", df.index.min().year)
col3.metric("Ending Year", df.index.max().year)

st.write("Dataset Preview")
st.dataframe(df.head(10), use_container_width=True)

st.write("Passenger Data Visualization")
st.line_chart(df["Passengers"])


# ---------------------------------
# MODEL FUNCTIONS
# ---------------------------------

def run_arima(train, steps):

    model = ARIMA(train, order=(2, 1, 2))

    fitted_model = model.fit()

    forecast = fitted_model.forecast(steps=steps)

    return np.array(forecast).flatten()


def run_sarima(train, steps):

    model = SARIMAX(
        train,
        order=(1, 1, 1),
        seasonal_order=(1, 1, 1, 12)
    )

    fitted_model = model.fit(disp=False)

    forecast = fitted_model.forecast(steps=steps)

    return np.array(forecast).flatten()


def run_lstm(train, steps):

    clear_session()

    scaler = MinMaxScaler()

    train_scaled = scaler.fit_transform(
        train.values.reshape(-1, 1)
    )

    X = []
    y = []

    for i in range(12, len(train_scaled)):

        X.append(train_scaled[i-12:i])
        y.append(train_scaled[i])

    X = np.array(X)
    y = np.array(y)

    inputs = Input(shape=(12, 1))

    x = LSTM(64, return_sequences=True)(inputs)

    x = Attention()([x, x])

    x = GlobalAveragePooling1D()(x)

    x = Dense(32, activation="relu")(x)

    outputs = Dense(1)(x)

    model = Model(inputs, outputs)

    model.compile(
        optimizer="adam",
        loss="mse"
    )

    model.fit(
        X,
        y,
        epochs=30,
        batch_size=8,
        verbose=0,
        shuffle=False
    )

    last_data = train_scaled[-12:].reshape(1, 12, 1)

    predictions = []

    for i in range(steps):

        pred = model.predict(last_data, verbose=0)

        predictions.append(pred[0, 0])

        last_data = np.concatenate(
            [
                last_data[:, 1:, :],
                pred.reshape(1, 1, 1)
            ],
            axis=1
        )

    forecast = scaler.inverse_transform(
        np.array(predictions).reshape(-1, 1)
    )

    return forecast.flatten()


# ---------------------------------
# FORECASTING
# ---------------------------------

st.header("2. Model Forecasting")

st.write(
    "Click the button below to train all three models "
    "and compare their forecasting results."
)

if st.button("Run All Models", type="primary"):

    train = df["Passengers"].iloc[:-12]
    test = df["Passengers"].iloc[-12:]

    test_results = {}
    future_results = {}
    metrics = []

    models = ["ARIMA", "SARIMA", "LSTM + Attention"]

    progress = st.progress(0)

    # ---------------------------------
    # TEST DATA FORECASTING
    # ---------------------------------

    st.subheader("Test Data Forecasting")

    for i, model_name in enumerate(models):

        try:

            with st.spinner("Running " + model_name + "..."):

                if model_name == "ARIMA":
                    forecast = run_arima(train, 12)

                elif model_name == "SARIMA":
                    forecast = run_sarima(train, 12)

                else:
                    forecast = run_lstm(train, 12)

                mae = mean_absolute_error(test, forecast)

                rmse = np.sqrt(
                    mean_squared_error(test, forecast)
                )

                test_results[model_name] = forecast

                metrics.append({
                    "Model": model_name,
                    "MAE": round(mae, 2),
                    "RMSE": round(rmse, 2)
                })

            st.success(model_name + " completed successfully!")

        except Exception as e:

            st.error(model_name + " failed: " + str(e))

        progress.progress((i + 1) / 3)

    # ---------------------------------
    # MODEL COMPARISON
    # ---------------------------------

    if len(metrics) == 0:

        st.error("No model completed successfully.")

    else:

        st.header("3. Model Performance Comparison")

        comparison = pd.DataFrame(metrics)

        comparison = comparison.sort_values(
            by="RMSE"
        ).reset_index(drop=True)

        st.dataframe(
            comparison,
            use_container_width=True,
            hide_index=True
        )

        best_model = comparison.iloc[0]["Model"]

        st.success(
            "Best Model based on RMSE: " + best_model
        )

        # ---------------------------------
        # TEST FORECAST GRAPH
        # ---------------------------------

        st.header("4. Actual vs Predicted Values")

        test_graph = pd.DataFrame(
            {"Actual": test.values},
            index=test.index
        )

        for name, values in test_results.items():

            test_graph[name] = values

        st.line_chart(test_graph)

        # ---------------------------------
        # FUTURE FORECASTING
        # ---------------------------------

        st.header("5. Future 12-Month Forecast")

        future_dates = pd.date_range(
            start=df.index[-1] + pd.offsets.MonthBegin(1),
            periods=12,
            freq="MS"
        )

        with st.spinner("Generating future forecasts..."):

            for model_name in models:

                try:

                    if model_name == "ARIMA":

                        future_forecast = run_arima(
                            df["Passengers"], 12
                        )

                    elif model_name == "SARIMA":

                        future_forecast = run_sarima(
                            df["Passengers"], 12
                        )

                    else:

                        future_forecast = run_lstm(
                            df["Passengers"], 12
                        )

                    future_results[model_name] = future_forecast

                except Exception as e:

                    st.warning(
                        model_name + " future forecast failed: " + str(e)
                    )

        if future_results:

            future_table = pd.DataFrame(
                future_results,
                index=future_dates
            )

            future_table.index.name = "Month"

            st.dataframe(
                future_table.round(2),
                use_container_width=True
            )

            st.subheader("Future Forecast Graph")

            st.line_chart(future_table)

        # ---------------------------------
        # PROJECT CONCLUSION
        # ---------------------------------

        st.header("6. Project Conclusion")

        st.write(
            "This project compares ARIMA, SARIMA and "
            "LSTM with Attention for monthly airline passenger forecasting."
        )

        st.write(
            "The model with the lowest RMSE on the test data "
            "performed best among the models that completed successfully."
        )

        st.write(
            "The comparison helps understand the performance "
            "of statistical and deep learning forecasting methods."
        )

        st.success("Project forecasting and comparison completed!")
