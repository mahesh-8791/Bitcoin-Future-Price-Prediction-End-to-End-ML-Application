import streamlit as st
import pandas as pd
import numpy as np
import joblib
import xgboost as xgb
import yfinance as yf
import plotly.graph_objects as go


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="Custom-Built Bitcoin ML Prediction",
    page_icon="₿",
    layout="wide"
)


# ============================================================
# LIVE BITCOIN DATA
# ============================================================

@st.cache_data(ttl=3600)
def load_bitcoin_data():

    btc = yf.download(
        "BTC-USD",
        period="max",
        interval="1d",
        auto_adjust=False,
        progress=False
    )

    btc = btc.reset_index()

    # Handle yfinance MultiIndex
    if isinstance(btc.columns, pd.MultiIndex):
        btc.columns = btc.columns.get_level_values(0)

    required_columns = [
        "Date",
        "Open",
        "High",
        "Low",
        "Close",
        "Adj Close",
        "Volume"
    ]

    btc = btc[required_columns].copy()

    btc["Date"] = pd.to_datetime(btc["Date"])

    numeric_columns = [
        "Open",
        "High",
        "Low",
        "Close",
        "Adj Close",
        "Volume"
    ]

    for col in numeric_columns:
        btc[col] = pd.to_numeric(
            btc[col],
            errors="coerce"
        )

    btc = btc.dropna(
        subset=[
            "Open",
            "High",
            "Low",
            "Close",
            "Volume"
        ]
    )

    btc = btc.sort_values("Date")
    btc = btc.drop_duplicates(
        subset="Date"
    )

    btc = btc.reset_index(drop=True)

    return btc


try:

    btc = load_bitcoin_data()

except Exception as e:

    st.error("Unable to download Bitcoin data.")
    st.code(str(e))
    st.stop()


# ============================================================
# FEATURE ENGINEERING
# ============================================================

def create_features(data):

    df = data.copy()

    # --------------------------------------------------------
    # RETURNS
    # --------------------------------------------------------

    df["Daily_Return"] = (
        df["Close"].pct_change()
    )

    df["Price_Change"] = (
        df["Close"].diff()
    )


    # --------------------------------------------------------
    # CLOSE LAGS
    # --------------------------------------------------------

    df["Close_Lag_1"] = (
        df["Close"].shift(1)
    )

    df["Close_Lag_3"] = (
        df["Close"].shift(3)
    )

    df["Close_Lag_7"] = (
        df["Close"].shift(7)
    )

    df["Close_Lag_14"] = (
        df["Close"].shift(14)
    )

    df["Close_Lag_30"] = (
        df["Close"].shift(30)
    )


    # --------------------------------------------------------
    # RETURN LAGS
    # EXACT NAMES REQUIRED BY TRAINED MODEL
    # --------------------------------------------------------

    df["Return_Lag_1"] = (
        df["Daily_Return"].shift(1)
    )

    df["Return_Lag_2"] = (
        df["Daily_Return"].shift(2)
    )

    df["Return_Lag_3"] = (
        df["Daily_Return"].shift(3)
    )

    df["Return_Lag_5"] = (
        df["Daily_Return"].shift(5)
    )

    df["Return_Lag_7"] = (
        df["Daily_Return"].shift(7)
    )

    df["Return_Lag_14"] = (
        df["Daily_Return"].shift(14)
    )

    df["Return_Lag_21"] = (
        df["Daily_Return"].shift(21)
    )

    df["Return_Lag_30"] = (
        df["Daily_Return"].shift(30)
    )


    # --------------------------------------------------------
    # MOVING AVERAGES
    # --------------------------------------------------------

    df["MA_7"] = (
        df["Close"].rolling(7).mean()
    )

    df["MA_14"] = (
        df["Close"].rolling(14).mean()
    )

    df["MA_21"] = (
        df["Close"].rolling(21).mean()
    )

    df["MA_30"] = (
        df["Close"].rolling(30).mean()
    )

    df["MA_50"] = (
        df["Close"].rolling(50).mean()
    )

    df["MA_100"] = (
        df["Close"].rolling(100).mean()
    )

    df["MA_200"] = (
        df["Close"].rolling(200).mean()
    )


    # --------------------------------------------------------
    # EMA
    # --------------------------------------------------------

    df["EMA_12"] = (
        df["Close"]
        .ewm(
            span=12,
            adjust=False
        )
        .mean()
    )

    df["EMA_26"] = (
        df["Close"]
        .ewm(
            span=26,
            adjust=False
        )
        .mean()
    )


    # --------------------------------------------------------
    # VOLATILITY
    # --------------------------------------------------------

    df["Volatility_7"] = (
        df["Daily_Return"]
        .rolling(7)
        .std()
    )

    df["Volatility_14"] = (
        df["Daily_Return"]
        .rolling(14)
        .std()
    )

    df["Volatility_30"] = (
        df["Daily_Return"]
        .rolling(30)
        .std()
    )


    # --------------------------------------------------------
    # PRICE RANGE
    # --------------------------------------------------------

    df["High_Low_Range"] = (
        (df["High"] - df["Low"])
        / df["Close"]
    )

    df["Open_Close_Range"] = (
        (df["Close"] - df["Open"])
        / df["Open"]
    )


    # --------------------------------------------------------
    # VOLUME
    # --------------------------------------------------------

    df["Volume_Change"] = (
        df["Volume"].pct_change()
    )

    df["Volume_MA_7"] = (
        df["Volume"]
        .rolling(7)
        .mean()
    )

    df["Volume_MA_30"] = (
        df["Volume"]
        .rolling(30)
        .mean()
    )

    df["Volume_Ratio"] = (
        df["Volume"]
        / df["Volume_MA_7"]
    )


    # --------------------------------------------------------
    # MOMENTUM
    # --------------------------------------------------------

    df["Momentum_7"] = (
        df["Close"]
        / df["Close"].shift(7)
        - 1
    )

    df["Momentum_14"] = (
        df["Close"]
        / df["Close"].shift(14)
        - 1
    )

    df["Momentum_30"] = (
        df["Close"]
        / df["Close"].shift(30)
        - 1
    )


    # --------------------------------------------------------
    # ROLLING HIGH / LOW
    # --------------------------------------------------------

    df["Rolling_Max_30"] = (
        df["Close"]
        .rolling(30)
        .max()
    )

    df["Rolling_Min_30"] = (
        df["Close"]
        .rolling(30)
        .min()
    )

    df["Rolling_Max_90"] = (
        df["Close"]
        .rolling(90)
        .max()
    )

    df["Rolling_Min_90"] = (
        df["Close"]
        .rolling(90)
        .min()
    )


    # --------------------------------------------------------
    # DISTANCE FROM MOVING AVERAGES
    # --------------------------------------------------------

    df["Distance_MA_50"] = (
        df["Close"]
        / df["MA_50"]
        - 1
    )

    df["Distance_MA_200"] = (
        df["Close"]
        / df["MA_200"]
        - 1
    )


    # --------------------------------------------------------
    # RSI
    # --------------------------------------------------------

    delta = df["Close"].diff()

    gain = delta.clip(
        lower=0
    )

    loss = -delta.clip(
        upper=0
    )

    avg_gain = (
        gain.rolling(14).mean()
    )

    avg_loss = (
        loss.rolling(14).mean()
    )

    rs = (
        avg_gain
        / avg_loss.replace(0, np.nan)
    )

    df["RSI_14"] = (
        100 - (100 / (1 + rs))
    )


    # --------------------------------------------------------
    # MACD
    # --------------------------------------------------------

    df["MACD"] = (
        df["EMA_12"]
        - df["EMA_26"]
    )

    df["MACD_Signal"] = (
        df["MACD"]
        .ewm(
            span=9,
            adjust=False
        )
        .mean()
    )

    # EXACT NAME EXPECTED BY MODEL
    df["MACD_Histogram"] = (
        df["MACD"]
        - df["MACD_Signal"]
    )


    # Additional alias
    df["MACD_Hist"] = (
        df["MACD_Histogram"]
    )


    # --------------------------------------------------------
    # BOLLINGER BANDS
    # --------------------------------------------------------

    bb_middle = (
        df["Close"]
        .rolling(20)
        .mean()
    )

    bb_std = (
        df["Close"]
        .rolling(20)
        .std()
    )

    df["BB_Middle"] = (
        bb_middle
    )

    df["BB_Upper"] = (
        bb_middle
        + 2 * bb_std
    )

    df["BB_Lower"] = (
        bb_middle
        - 2 * bb_std
    )

    df["BB_Width"] = (
        (df["BB_Upper"] - df["BB_Lower"])
        / df["BB_Middle"]
    )

    df["BB_Position"] = (
        (df["Close"] - df["BB_Lower"])
        /
        (
            df["BB_Upper"]
            - df["BB_Lower"]
        )
    )


    # --------------------------------------------------------
    # TIME FEATURES
    # --------------------------------------------------------

    df["Day_of_Week"] = (
        df["Date"].dt.dayofweek
    )

    df["Month"] = (
        df["Date"].dt.month
    )


    # --------------------------------------------------------
    # CLEAN
    # --------------------------------------------------------

    df = df.replace(
        [np.inf, -np.inf],
        np.nan
    )

    return df


feature_data = create_features(btc)


# ============================================================
# LOAD MODEL
# ============================================================

try:

    model = xgb.XGBClassifier()

    model.load_model(
        "final_models/bitcoin_classification_xgb.json"
    )

except Exception as e:

    st.error("Unable to load XGBoost model.")
    st.code(str(e))
    st.stop()


# ============================================================
# LOAD FEATURE LIST
# ============================================================

try:

    feature_columns = joblib.load(
        "final_models/enhanced_feature_columns.pkl"
    )

except Exception as e:

    st.error("Unable to load model feature list.")
    st.code(str(e))
    st.stop()


# ============================================================
# LOAD THRESHOLD
# ============================================================

try:

    threshold = float(
        joblib.load(
            "final_models/classification_threshold.pkl"
        )
    )

except Exception:

    threshold = 0.30


# ============================================================
# LATEST DATA
# ============================================================

latest = btc.iloc[-1]

latest_date = latest["Date"]

latest_price = float(
    latest["Close"]
)

latest_high = float(
    latest["High"]
)

latest_low = float(
    latest["Low"]
)

latest_open = float(
    latest["Open"]
)

latest_volume = float(
    latest["Volume"]
)


# ============================================================
# MAIN TITLE
# ============================================================

st.title(
    "₿ Custom-Built Bitcoin ML Prediction"
)

st.write(
    "Enhanced machine learning system for Bitcoin "
    "market-direction prediction and expected price analysis."
)


# ============================================================
# CURRENT BTC METRICS
# ============================================================

c1, c2, c3, c4 = st.columns(4)

with c1:

    st.metric(
        "Latest BTC Price",
        f"${latest_price:,.2f}"
    )

with c2:

    st.metric(
        "Today's High",
        f"${latest_high:,.2f}"
    )

with c3:

    st.metric(
        "Today's Low",
        f"${latest_low:,.2f}"
    )

with c4:

    st.metric(
        "Trading Volume",
        f"{latest_volume:,.0f}"
    )


# ============================================================
# MARKET ANALYSIS
# ============================================================

st.divider()

st.header("📊 Bitcoin Market Analysis")

st.write(
    "Green candles indicate an increase from Open to Close. "
    "Red candles indicate a decrease from Open to Close."
)


# ------------------------------------------------------------
# HISTORICAL CANDLESTICK
# ------------------------------------------------------------

historical_chart = btc.tail(365)

candle_fig = go.Figure()

candle_fig.add_trace(
    go.Candlestick(
        x=historical_chart["Date"],
        open=historical_chart["Open"],
        high=historical_chart["High"],
        low=historical_chart["Low"],
        close=historical_chart["Close"],
        increasing_line_color="green",
        decreasing_line_color="red",
        increasing_fillcolor="green",
        decreasing_fillcolor="red"
    )
)

candle_fig.update_layout(
    title="Bitcoin Historical OHLC",
    xaxis_title="Date",
    yaxis_title="Price (USD)",
    xaxis_rangeslider_visible=False,
    height=600
)

st.plotly_chart(
    candle_fig,
    use_container_width=True
)


# ============================================================
# HISTORICAL DATE ANALYSIS
# ============================================================

st.subheader(
    "🔎 Historical Date Analysis"
)

selected_date = st.date_input(
    "Select a historical Bitcoin date",
    value=latest_date.date(),
    min_value=btc["Date"].min().date(),
    max_value=latest_date.date()
)

selected_timestamp = pd.Timestamp(
    selected_date
)

selected_rows = btc[
    btc["Date"] == selected_timestamp
]

if not selected_rows.empty:

    selected = selected_rows.iloc[-1]

    d1, d2, d3, d4, d5 = st.columns(5)

    with d1:

        st.metric(
            "Open",
            f"${float(selected['Open']):,.2f}"
        )

    with d2:

        st.metric(
            "High",
            f"${float(selected['High']):,.2f}"
        )

    with d3:

        st.metric(
            "Low",
            f"${float(selected['Low']):,.2f}"
        )

    with d4:

        st.metric(
            "Close",
            f"${float(selected['Close']):,.2f}"
        )

    with d5:

        st.metric(
            "Volume",
            f"{float(selected['Volume']):,.0f}"
        )


# ============================================================
# ML PREDICTION
# ============================================================

st.divider()

st.header(
    "₿ Custom-Built Bitcoin ML Prediction"
)

st.write(
    "The enhanced XGBoost model uses technical, momentum, "
    "volatility, moving-average, volume, RSI, MACD and "
    "Bollinger-band features."
)


# ============================================================
# SESSION STATE
# ============================================================

if "prediction_done" not in st.session_state:

    st.session_state.prediction_done = False

if "up_probability" not in st.session_state:

    st.session_state.up_probability = 0.0

if "down_probability" not in st.session_state:

    st.session_state.down_probability = 0.0

if "prediction_direction" not in st.session_state:

    st.session_state.prediction_direction = ""

if "expected_return" not in st.session_state:

    st.session_state.expected_return = 0.0

if "expected_next_price" not in st.session_state:

    st.session_state.expected_next_price = 0.0


# ============================================================
# RUN ML PREDICTION
# ============================================================

if st.button(
    "🚀 Run ML Prediction",
    use_container_width=True
):

    # --------------------------------------------------------
    # Verify features
    # --------------------------------------------------------

    missing_features = [
        col
        for col in feature_columns
        if col not in feature_data.columns
    ]

    if missing_features:

        st.error(
            "The application could not create the "
            "exact features required by the trained model."
        )

        st.write(missing_features)

        st.stop()


    # --------------------------------------------------------
    # Prepare latest row
    # --------------------------------------------------------

    model_input = feature_data[
        feature_columns
    ].iloc[-1:].copy()

    model_input = model_input.replace(
        [np.inf, -np.inf],
        np.nan
    )

    model_input = model_input.ffill()
    model_input = model_input.bfill()
    model_input = model_input.fillna(0)


    # --------------------------------------------------------
    # XGBOOST PREDICTION
    # --------------------------------------------------------

    probabilities = model.predict_proba(
        model_input
    )[0]

    down_probability = float(
        probabilities[0]
    )

    up_probability = float(
        probabilities[1]
    )


    # --------------------------------------------------------
    # DIRECTION
    # --------------------------------------------------------

    if up_probability >= threshold:

        direction = "UP"

    else:

        direction = "DOWN"


    # --------------------------------------------------------
    # HISTORICAL RETURN BEHAVIOR
    # --------------------------------------------------------

    returns = (
        btc["Close"]
        .pct_change()
        .dropna()
    )

    positive_returns = returns[
        returns > 0
    ]

    negative_returns = returns[
        returns < 0
    ]

    positive_median = (
        positive_returns.median()
    )

    negative_median = (
        negative_returns.median()
    )

    if pd.isna(positive_median):

        positive_median = 0.01

    if pd.isna(negative_median):

        negative_median = -0.01


    # --------------------------------------------------------
    # EXPECTED RETURN
    # --------------------------------------------------------

    expected_return = (
        up_probability
        * positive_median
        +
        down_probability
        * negative_median
    )


    # --------------------------------------------------------
    # EXPECTED NEXT PRICE
    # --------------------------------------------------------

    expected_next_price = (
        latest_price
        * (1 + expected_return)
    )


    # --------------------------------------------------------
    # SAVE RESULTS
    # --------------------------------------------------------

    st.session_state.prediction_done = True

    st.session_state.up_probability = (
        up_probability
    )

    st.session_state.down_probability = (
        down_probability
    )

    st.session_state.prediction_direction = (
        direction
    )

    st.session_state.expected_return = (
        expected_return
    )

    st.session_state.expected_next_price = (
        expected_next_price
    )


# ============================================================
# DISPLAY NEXT-DAY PREDICTION
# ============================================================

if st.session_state.prediction_done:

    up_probability = (
        st.session_state.up_probability
    )

    down_probability = (
        st.session_state.down_probability
    )

    direction = (
        st.session_state.prediction_direction
    )

    expected_return = (
        st.session_state.expected_return
    )

    expected_next_price = (
        st.session_state.expected_next_price
    )


    st.subheader(
        "🎯 Next-Day ML Prediction"
    )


    n1, n2, n3, n4 = st.columns(4)

    with n1:

        st.metric(
            "Current BTC Price",
            f"${latest_price:,.2f}"
        )

    with n2:

        st.metric(
            "Expected Next-Day Price",
            f"${expected_next_price:,.2f}"
        )

    with n3:

        st.metric(
            "Expected Return",
            f"{expected_return * 100:.2f}%"
        )

    with n4:

        if direction == "UP":

            direction_display = "📈 UP"

        else:

            direction_display = "📉 DOWN"

        st.metric(
            "Predicted Direction",
            direction_display
        )


    # ========================================================
    # XGBOOST PROBABILITIES
    # ========================================================

    st.subheader(
        "📊 XGBoost Market Probabilities"
    )

    p1, p2, p3 = st.columns(3)

    with p1:

        st.metric(
            "UP Probability",
            f"{up_probability * 100:.2f}%"
        )

    with p2:

        st.metric(
            "DOWN Probability",
            f"{down_probability * 100:.2f}%"
        )

    with p3:

        st.metric(
            "Decision Threshold",
            f"{threshold:.2f}"
        )

    st.info(
        "Expected price is estimated from the current BTC price, "
        "XGBoost directional probabilities, and historical "
        "next-day return behavior. It is an expected-value estimate, "
        "not a guaranteed future price."
    )


    # ========================================================
    # FUTURE EXPECTED PRICE
    # ========================================================

    st.divider()

    st.subheader(
        "📅 Future Expected Bitcoin Price"
    )

    st.write(
        "Select the number of days ahead to view the expected "
        "Bitcoin price."
    )


    forecast_days = st.selectbox(
        "Select Forecast Days",
        [1, 5, 7, 30],
        index=0,
        key="forecast_days"
    )


    # ========================================================
    # FUTURE FORECAST
    # ========================================================

    future_dates = pd.date_range(
        start=latest_date
        + pd.Timedelta(days=1),
        periods=forecast_days,
        freq="D"
    )

    future_prices = []

    forecast_price = latest_price

    for _ in range(forecast_days):

        forecast_price = (
            forecast_price
            * (1 + expected_return)
        )

        future_prices.append(
            forecast_price
        )


    expected_future_price = (
        future_prices[-1]
    )

    expected_future_date = (
        future_dates[-1]
    )


    # ========================================================
    # EXPECTED PRICE CARD
    # ========================================================

    st.subheader(
        f"🎯 Expected Bitcoin Price After "
        f"{forecast_days} Day(s)"
    )

    f1, f2, f3, f4 = st.columns(4)

    with f1:

        st.metric(
            "Current BTC Price",
            f"${latest_price:,.2f}"
        )

    with f2:

        st.metric(
            f"Expected Price ({forecast_days} Day)",
            f"${expected_future_price:,.2f}"
        )

    with f3:

        forecast_change = (
            expected_future_price
            / latest_price
            - 1
        )

        st.metric(
            "Expected Change",
            f"{forecast_change * 100:.2f}%"
        )

    with f4:

        st.metric(
            "Expected Date",
            expected_future_date.strftime(
                "%Y-%m-%d"
            )
        )


    # ========================================================
    # FORECAST DETAILS
    # ========================================================

    st.subheader(
        "📋 Forecast Details"
    )

    forecast_table = pd.DataFrame(
        {
            "Date": future_dates,
            "Expected Price (USD)": future_prices
        }
    )

    forecast_table[
        "Expected Price (USD)"
    ] = forecast_table[
        "Expected Price (USD)"
    ].round(2)

    forecast_table[
        "Change from Current (%)"
    ] = (
        forecast_table[
            "Expected Price (USD)"
        ]
        / latest_price
        - 1
    ) * 100

    forecast_table[
        "Change from Current (%)"
    ] = forecast_table[
        "Change from Current (%)"
    ].round(2)

    st.dataframe(
        forecast_table,
        use_container_width=True,
        hide_index=True
    )


    # ========================================================
    # ZIGZAG HISTORICAL VS EXPECTED PRICE
    # ========================================================

    st.subheader(
        "📈 Historical vs Expected Bitcoin Price"
    )

    # Last 90 historical days
    historical_plot = btc.tail(90).copy()

    graph_dates = list(
        historical_plot["Date"]
    ) + list(
        future_dates
    )

    graph_prices = list(
        historical_plot["Close"]
    ) + list(
        future_prices
    )


    zigzag_fig = go.Figure()


    # --------------------------------------------------------
    # HISTORICAL ACTUAL PRICE
    # --------------------------------------------------------

    zigzag_fig.add_trace(
        go.Scatter(
            x=historical_plot["Date"],
            y=historical_plot["Close"],
            mode="lines+markers",
            name="Historical Actual Price",
            line=dict(
                width=2
            ),
            marker=dict(
                size=4
            )
        )
    )


    # --------------------------------------------------------
    # EXPECTED FUTURE PRICE
    # --------------------------------------------------------

    zigzag_fig.add_trace(
        go.Scatter(
            x=future_dates,
            y=future_prices,
            mode="lines+markers",
            name="Expected Future Price",
            line=dict(
                width=3,
                dash="dash"
            ),
            marker=dict(
                size=7
            )
        )
    )


    # --------------------------------------------------------
    # CONNECT LAST ACTUAL TO FIRST EXPECTED
    # --------------------------------------------------------

    connection_dates = [
        historical_plot["Date"].iloc[-1],
        future_dates[0]
    ]

    connection_prices = [
        historical_plot["Close"].iloc[-1],
        future_prices[0]
    ]

    zigzag_fig.add_trace(
        go.Scatter(
            x=connection_dates,
            y=connection_prices,
            mode="lines",
            name="Forecast Connection",
            showlegend=False,
            line=dict(
                width=3,
                dash="dash"
            )
        )
    )


    zigzag_fig.update_layout(
        title=(
            f"Historical vs Expected Bitcoin Price "
            f"({forecast_days}-Day Forecast)"
        ),
        xaxis_title="Date",
        yaxis_title="Bitcoin Price (USD)",
        height=600,
        hovermode="x unified"
    )

    st.plotly_chart(
        zigzag_fig,
        use_container_width=True
    )


    # ========================================================
    # EXPECTED FUTURE MARKET MOVEMENT
    # ========================================================

    st.subheader(
        "🕯️ Expected Future Market Movement"
    )


    future_open = []
    future_high = []
    future_low = []
    future_close = []

    previous_close = latest_price


    for price in future_prices:

        open_price = previous_close

        estimated_range = max(
            abs(expected_return),
            0.005
        )


        if direction == "UP":

            high_price = (
                price
                * (1 + estimated_range)
            )

            low_price = (
                open_price
                * (1 - estimated_range)
            )

        else:

            high_price = (
                open_price
                * (1 + estimated_range)
            )

            low_price = (
                price
                * (1 - estimated_range)
            )


        future_open.append(
            open_price
        )

        future_high.append(
            high_price
        )

        future_low.append(
            low_price
        )

        future_close.append(
            price
        )

        previous_close = price


    future_candle_fig = go.Figure()


    future_candle_fig.add_trace(
        go.Candlestick(
            x=future_dates,
            open=future_open,
            high=future_high,
            low=future_low,
            close=future_close,
            increasing_line_color="green",
            decreasing_line_color="red",
            increasing_fillcolor="green",
            decreasing_fillcolor="red"
        )
    )


    future_candle_fig.update_layout(
        title=(
            f"Expected Future Bitcoin Movement "
            f"({forecast_days} Day)"
        ),
        xaxis_title="Date",
        yaxis_title="Price (USD)",
        xaxis_rangeslider_visible=False,
        height=600
    )


    st.plotly_chart(
        future_candle_fig,
        use_container_width=True
    )


# ============================================================
# MODEL INFORMATION
# ============================================================

st.divider()

st.subheader(
    "🧠 Model Information"
)

m1, m2, m3 = st.columns(3)

with m1:

    st.write("**Model**")
    st.write("XGBoost Classifier")

with m2:

    st.write("**Enhanced Features**")
    st.write("54")

with m3:

    st.write("**Classification Threshold**")
    st.write(f"{threshold:.2f}")


st.write(
    "The XGBoost model predicts Bitcoin market direction. "
    "The expected price is a statistical scenario derived "
    "from the model's directional probabilities and historical "
    "Bitcoin return behavior."
)


# ============================================================
# DISCLAIMER
# ============================================================

st.divider()

st.warning(
    "This application is an educational machine-learning "
    "project. Bitcoin prices are highly volatile and "
    "unpredictable. Predictions are estimates and are "
    "not financial advice."
)