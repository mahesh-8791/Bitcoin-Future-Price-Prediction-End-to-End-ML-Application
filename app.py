import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Bitcoin AI Predictor",
    page_icon="₿",
    layout="wide"
)


# ==========================================
# LOAD DATA AND MODELS
# ==========================================

btc = pd.read_csv("data/bitcoin_data.csv")
btc["Date"] = pd.to_datetime(btc["Date"])

regression_model = joblib.load(
    "models/bitcoin_regression_model.pkl"
)

classification_model = joblib.load(
    "models/bitcoin_classification_model.pkl"
)

feature_columns = joblib.load(
    "models/feature_columns.pkl"
)


# ==========================================
# FEATURE ENGINEERING
# ==========================================

def create_features(data):

    data = data.copy()

    data["Daily_Return"] = (
        data["Close"].pct_change()
    )

    data["Price_Change"] = (
        data["Close"].diff()
    )

    data["MA_7"] = (
        data["Close"]
        .rolling(7)
        .mean()
    )

    data["MA_14"] = (
        data["Close"]
        .rolling(14)
        .mean()
    )

    data["MA_30"] = (
        data["Close"]
        .rolling(30)
        .mean()
    )

    data["MA_90"] = (
        data["Close"]
        .rolling(90)
        .mean()
    )

    data["Volatility_7"] = (
        data["Daily_Return"]
        .rolling(7)
        .std()
    )

    data["Volatility_30"] = (
        data["Daily_Return"]
        .rolling(30)
        .std()
    )

    data["High_Low_Range"] = (
        data["High"] - data["Low"]
    )

    data["Open_Close_Range"] = (
        data["Close"] - data["Open"]
    )

    data["Volume_Change"] = (
        data["Volume"].pct_change()
    )

    return data


# ==========================================
# TITLE
# ==========================================

st.title("₿ Bitcoin AI Price Prediction")

st.write(
    "Machine Learning system for Bitcoin "
    "price and market-direction prediction."
)


# ==========================================
# CURRENT MARKET SUMMARY
# ==========================================

latest = btc.iloc[-1]

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Latest BTC Price",
    f"${latest['Close']:,.2f}"
)

col2.metric(
    "Today's High",
    f"${latest['High']:,.2f}"
)

col3.metric(
    "Today's Low",
    f"${latest['Low']:,.2f}"
)

col4.metric(
    "Trading Volume",
    f"{latest['Volume']:,.0f}"
)


# ==========================================
# HISTORICAL CANDLESTICK CHART
# ==========================================

st.divider()

st.header("📊 Bitcoin Market Analysis")

st.write(
    "Green candles indicate that the closing price "
    "was higher than the opening price. Red candles "
    "indicate that the closing price was lower."
)

chart_data = btc.tail(120)

fig = go.Figure(
    data=[
        go.Candlestick(
            x=chart_data["Date"],
            open=chart_data["Open"],
            high=chart_data["High"],
            low=chart_data["Low"],
            close=chart_data["Close"],
            increasing_line_color="green",
            decreasing_line_color="red"
        )
    ]
)

fig.update_layout(
    title="Bitcoin OHLC Candlestick Chart",
    xaxis_title="Date",
    yaxis_title="Price (USD)",
    xaxis_rangeslider_visible=False,
    height=600
)

st.plotly_chart(
    fig,
    use_container_width=True
)


# ==========================================
# HISTORICAL DATE ANALYSIS
# ==========================================

st.subheader("🔎 Historical Date Analysis")

selected_date = st.date_input(
    "Select a historical Bitcoin date",
    value=btc["Date"].iloc[-1],
    min_value=btc["Date"].min(),
    max_value=btc["Date"].iloc[-1]
)

selected_date = pd.Timestamp(
    selected_date
)

matching_data = btc[
    btc["Date"] == selected_date
]

if matching_data.empty:

    st.warning(
        "No Bitcoin data is available for this date."
    )

else:

    selected_row = matching_data.iloc[-1]

    c1, c2, c3, c4, c5 = st.columns(5)

    c1.metric(
        "Open",
        f"${selected_row['Open']:,.2f}"
    )

    c2.metric(
        "High",
        f"${selected_row['High']:,.2f}"
    )

    c3.metric(
        "Low",
        f"${selected_row['Low']:,.2f}"
    )

    c4.metric(
        "Close",
        f"${selected_row['Close']:,.2f}"
    )

    c5.metric(
        "Volume",
        f"{selected_row['Volume']:,.0f}"
    )


# ==========================================
# FUTURE PRICE FORECAST
# ==========================================

st.divider()

st.header("🔮 Future Bitcoin Price Forecast")

st.write(
    "Select how many future days you want the "
    "machine learning model to forecast."
)

forecast_days = st.selectbox(
    "Forecast Horizon",
    [1, 5, 7, 30],
    index=1
)


# ==========================================
# FORECAST BUTTON
# ==========================================

if st.button(
    "🚀 Predict Future Bitcoin Price",
    use_container_width=True
):

    # Start from complete historical data
    forecast_data = btc[
        [
            "Date",
            "Open",
            "High",
            "Low",
            "Close",
            "Volume"
        ]
    ].copy()


    future_predictions = []
    future_dates = []


    # ======================================
    # RECURSIVE FORECAST
    # ======================================

    for day in range(forecast_days):

        # Create required features
        feature_data = create_features(
            forecast_data
        )

        # Take latest row
        latest_features = feature_data[
            feature_columns
        ].iloc[-1:].copy()


        # Check for missing values
        if latest_features.isnull().any().any():

            st.error(
                "Unable to calculate all required "
                "technical indicators."
            )

            st.stop()


        # Predict next-day percentage return
        predicted_return = (
            regression_model
            .predict(latest_features)[0]
        )


        # Current latest price
        current_close = (
            forecast_data["Close"].iloc[-1]
        )


        # Convert return into price
        predicted_close = (
            current_close *
            (1 + predicted_return)
        )


        # Prevent unrealistic negative price
        predicted_close = max(
            predicted_close,
            0
        )


        # ==================================
        # ESTIMATE FUTURE OHLC
        # ==================================

        predicted_open = current_close

        predicted_high = (
            max(
                predicted_open,
                predicted_close
            ) * 1.005
        )

        predicted_low = (
            min(
                predicted_open,
                predicted_close
            ) * 0.995
        )

        predicted_volume = (
            forecast_data["Volume"].iloc[-1]
        )


        # Next date
        next_date = (
            forecast_data["Date"].iloc[-1]
            + pd.Timedelta(days=1)
        )


        # Save prediction
        future_dates.append(
            next_date
        )

        future_predictions.append(
            predicted_close
        )


        # ==================================
        # ADD PREDICTED DAY
        # ==================================

        new_day = pd.DataFrame({
            "Date": [next_date],
            "Open": [predicted_open],
            "High": [predicted_high],
            "Low": [predicted_low],
            "Close": [predicted_close],
            "Volume": [predicted_volume]
        })


        forecast_data = pd.concat(
            [
                forecast_data,
                new_day
            ],
            ignore_index=True
        )


    # ==========================================
    # FORECAST DATAFRAME
    # ==========================================

    forecast_df = pd.DataFrame({
        "Date": future_dates,
        "Predicted Price": future_predictions
    })


    # ==========================================
    # NEXT-DAY RESULT
    # ==========================================

    latest_price = btc["Close"].iloc[-1]

    next_day_price = (
        future_predictions[0]
    )


    if next_day_price > latest_price:

        direction = "📈 UP"

    else:

        direction = "📉 DOWN"


    # ==========================================
    # DISPLAY MAIN RESULT
    # ==========================================

    st.subheader(
        "🎯 Next-Day Prediction"
    )

    result1, result2 = st.columns(2)

    result1.metric(
        "Predicted Next-Day BTC Price",
        f"${next_day_price:,.2f}"
    )

    result2.metric(
        "Predicted Direction",
        direction
    )


    # ==========================================
    # FUTURE FORECAST TABLE
    # ==========================================

    st.subheader(
        "📅 Future Price Predictions"
    )

    display_forecast = forecast_df.copy()

    display_forecast[
        "Predicted Price"
    ] = display_forecast[
        "Predicted Price"
    ].map(
        lambda x: f"${x:,.2f}"
    )

    st.dataframe(
        display_forecast,
        use_container_width=True,
        hide_index=True
    )


    # ==========================================
    # FUTURE PRICE CHART
    # ==========================================

    st.subheader(
        "📈 Future Bitcoin Price Forecast"
    )

    recent_history = btc.tail(30)

    fig_forecast = go.Figure()


    # Historical prices
    fig_forecast.add_trace(
        go.Scatter(
            x=recent_history["Date"],
            y=recent_history["Close"],
            mode="lines",
            name="Historical Price"
        )
    )


    # Future predictions
    fig_forecast.add_trace(
        go.Scatter(
            x=future_dates,
            y=future_predictions,
            mode="lines+markers",
            name="Predicted Price"
        )
    )


    fig_forecast.update_layout(
        title="Historical vs Future Bitcoin Price",
        xaxis_title="Date",
        yaxis_title="Price (USD)",
        height=550
    )


    st.plotly_chart(
        fig_forecast,
        use_container_width=True
    )


    # ==========================================
    # FUTURE FORECAST CANDLESTICKS
    # ==========================================

    st.subheader(
        "🕯️ Forecasted Future Market Movement"
    )

    future_candle_data = pd.DataFrame({
        "Date": future_dates,
        "Open": [
            btc["Close"].iloc[-1]
            if i == 0
            else future_predictions[i - 1]
            for i in range(forecast_days)
        ],
        "High": [
            max(
                btc["Close"].iloc[-1]
                if i == 0
                else future_predictions[i - 1],
                future_predictions[i]
            ) * 1.005
            for i in range(forecast_days)
        ],
        "Low": [
            min(
                btc["Close"].iloc[-1]
                if i == 0
                else future_predictions[i - 1],
                future_predictions[i]
            ) * 0.995
            for i in range(forecast_days)
        ],
        "Close": future_predictions
    })


    future_candle_fig = go.Figure(
        data=[
            go.Candlestick(
                x=future_candle_data["Date"],
                open=future_candle_data["Open"],
                high=future_candle_data["High"],
                low=future_candle_data["Low"],
                close=future_candle_data["Close"],
                increasing_line_color="green",
                decreasing_line_color="red"
            )
        ]
    )


    future_candle_fig.update_layout(
        title="Predicted Future Bitcoin Candlesticks",
        xaxis_title="Date",
        yaxis_title="Predicted Price (USD)",
        xaxis_rangeslider_visible=False,
        height=500
    )


    st.plotly_chart(
        future_candle_fig,
        use_container_width=True
    )


    # ==========================================
    # DISCLAIMER
    # ==========================================

    st.info(
        "⚠️ Future prices are recursive machine-learning "
        "forecasts. Prediction uncertainty increases "
        "with the forecast horizon. This application "
        "is for educational purposes and is not financial advice."
    )