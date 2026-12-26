
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from datetime import datetime

st.set_page_config(
    page_title="Gamma Blast Radar",
    page_icon="📡",
    layout="wide"
)

st.title("📡 NIFTY + SENSEX GAMMA BLAST RADAR")
st.caption("Experimental trading signals | Free edition")

st.warning(
    "Demo mode generates simulated prices, NOT live market data. "
    "Use CSV upload to analyse actual market data. Signals are experimental."
)

# ---------------- SETTINGS ----------------

index_name = st.sidebar.selectbox(
    "Select Index",
    ["NIFTY 50", "SENSEX"]
)

mode = st.sidebar.radio(
    "Data Source",
    ["Demo Mode", "Upload Real OHLC CSV"]
)

# ---------------- DATA ----------------

def create_demo_data():
    np.random.seed(42)
    n = 250

    base = 26000 if index_name == "NIFTY 50" else 85000

    changes = np.random.normal(0, base * 0.001, n)
    close = base + np.cumsum(changes)

    open_price = np.roll(close, 1)
    open_price[0] = close[0]

    high = np.maximum(open_price, close) + np.random.uniform(
        base * 0.0001, base * 0.0008, n
    )
    low = np.minimum(open_price, close) - np.random.uniform(
        base * 0.0001, base * 0.0008, n
    )

    return pd.DataFrame({
        "Date": pd.date_range(end=datetime.now(), periods=n, freq="5min"),
        "Open": open_price,
        "High": high,
        "Low": low,
        "Close": close,
        "Volume": np.random.randint(1000, 10000, n)
    })


def prepare_data(df):
    df.columns = [str(c).strip().capitalize() for c in df.columns]

    required = ["Open", "High", "Low", "Close"]

    if not all(c in df.columns for c in required):
        raise ValueError(
            "CSV must contain Open, High, Low and Close columns."
        )

    for c in required:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df = df.dropna(subset=required).reset_index(drop=True)

    if len(df) < 30:
        raise ValueError("Please upload at least 30 candles.")

    if "Volume" not in df.columns:
        df["Volume"] = 0

    return df


if mode == "Demo Mode":
    df = create_demo_data()
    st.info("DEMO DATA — Do not use these signals for real trades.")
else:
    uploaded = st.sidebar.file_uploader(
        "Upload OHLC CSV",
        type=["csv"]
    )

    if uploaded is None:
        st.info(
            "Upload a CSV containing Open, High, Low and Close columns."
        )
        st.stop()

    try:
        df = prepare_data(pd.read_csv(uploaded))
    except Exception as e:
        st.error(str(e))
        st.stop()

# ---------------- INDICATORS ----------------

df["EMA9"] = df["Close"].ewm(span=9, adjust=False).mean()
df["EMA21"] = df["Close"].ewm(span=21, adjust=False).mean()

delta = df["Close"].diff()
gain = delta.clip(lower=0).rolling(14).mean()
loss = (-delta.clip(upper=0)).rolling(14).mean()

rs = gain / loss.replace(0, np.nan)
df["RSI"] = 100 - (100 / (1 + rs))
df["RSI"] = df["RSI"].fillna(50)

df["ATR"] = pd.concat([
    df["High"] - df["Low"],
    (df["High"] - df["Close"].shift()).abs(),
    (df["Low"] - df["Close"].shift()).abs()
], axis=1).max(axis=1).rolling(14).mean()

df["ATR"] = df["ATR"].fillna(
    (df["High"] - df["Low"]).rolling(14).mean()
).fillna(0)

# ---------------- SIGNAL ENGINE ----------------

df["Signal"] = "WAIT"

bullish = (
    (df["EMA9"] > df["EMA21"]) &
    (df["Close"] > df["EMA9"]) &
    (df["RSI"] > 55) &
    (df["RSI"] < 75)
)

bearish = (
    (df["EMA9"] < df["EMA21"]) &
    (df["Close"] < df["EMA9"]) &
    (df["RSI"] < 45) &
    (df["RSI"] > 25)
)

df.loc[bullish, "Signal"] = "BUY CALL"
df.loc[bearish, "Signal"] = "BUY PUT"

last = df.iloc[-1]
signal = last["Signal"]
price = float(last["Close"])
atr = float(last["ATR"])

# ---------------- DASHBOARD ----------------

c1, c2, c3, c4 = st.columns(4)

c1.metric("Index", index_name)
c2.metric("Current Close", f"{price:,.2f}")
c3.metric("RSI", f"{last['RSI']:.1f}")
c4.metric("EMA Trend",
          "BULLISH" if last["EMA9"] > last["EMA21"] else "BEARISH")

st.divider()

st.subheader("🚦 CURRENT TRADING SIGNAL")

if signal == "BUY CALL":
    st.success("BUY CALL — Bullish conditions detected")
    stop = price - 1.5 * atr
    target1 = price + 1.5 * atr
    target2 = price + 3 * atr

elif signal == "BUY PUT":
    st.error("BUY PUT — Bearish conditions detected")
    stop = price + 1.5 * atr
    target1 = price - 1.5 * atr
    target2 = price - 3 * atr

else:
    st.warning("WAIT — No qualifying entry right now")
    stop = target1 = target2 = None

if signal != "WAIT":
    a, b, c, d = st.columns(4)
    a.metric("Underlying Entry", f"{price:,.2f}")
    b.metric("Underlying Stop Loss", f"{stop:,.2f}")
    c.metric("Target 1", f"{target1:,.2f}")
    d.metric("Target 2", f"{target2:,.2f}")

    st.caption(
        "These are index-price levels, NOT option premium entry, "
        "stop-loss or targets. Confirm the option contract separately."
    )

# ---------------- PRICE CHART ----------------

st.subheader("📈 Candlestick Chart")

fig = go.Figure()

fig.add_trace(go.Candlestick(
    x=df.index,
    open=df["Open"],
    high=df["High"],
    low=df["Low"],
    close=df["Close"],
    name="Price"
))

fig.add_trace(go.Scatter(
    x=df.index,
    y=df["EMA9"],
    name="EMA 9"
))

fig.add_trace(go.Scatter(
    x=df.index,
    y=df["EMA21"],
    name="EMA 21"
))

fig.update_layout(
    height=550,
    xaxis_rangeslider_visible=False,
    template="plotly_dark"
)

st.plotly_chart(fig, use_container_width=True)

# ---------------- RSI ----------------

st.subheader("RSI Indicator")

rsi_fig = go.Figure()
rsi_fig.add_trace(go.Scatter(
    x=df.index,
    y=df["RSI"],
    name="RSI"
))
rsi_fig.add_hline(y=70, line_dash="dash")
rsi_fig.add_hline(y=30, line_dash="dash")
rsi_fig.update_layout(height=250, template="plotly_dark")

st.plotly_chart(rsi_fig, use_container_width=True)

# ---------------- OPTION CHAIN ----------------

st.divider()
st.subheader("⚡ OPTION CHAIN ANALYSER")

st.write(
    "Upload a normalized option-chain CSV to compare available contracts."
)

option_file = st.file_uploader(
    "Option Chain CSV",
    type=["csv"],
    key="options"
)

if option_file:
    try:
        options = pd.read_csv(option_file)
        options.columns = [str(c).strip().lower() for c in options.columns]

        required = ["strike", "option_type", "ltp"]

        if not all(c in options.columns for c in required):
            st.error(
                "Required columns: strike, option_type, ltp"
            )
        else:
            for col in [
                "strike", "ltp", "oi", "oi_change",
                "volume", "iv", "delta", "gamma"
            ]:
                if col in options.columns:
                    options[col] = pd.to_numeric(
                        options[col], errors="coerce"
                    )

            options["option_type"] = (
                options["option_type"].astype(str).str.upper()
            )

            options["distance"] = (
                options["strike"] - price
            ).abs()

            if signal == "BUY CALL":
                shortlist = options[
                    options["option_type"].isin(["CE", "CALL"])
                ].copy()
            elif signal == "BUY PUT":
                shortlist = options[
                    options["option_type"].isin(["PE", "PUT"])
                ].copy()
            else:
                shortlist = options.copy()

            shortlist = shortlist.sort_values("distance").head(10)

            st.dataframe(
                shortlist.drop(columns=["distance"]),
                use_container_width=True
            )

            st.caption(
                "Contract selection is a shortlist only. "
                "Check expiry, liquidity, spread and actual quotes."
            )

    except Exception as e:
        st.error(f"Option-chain processing error: {e}")

# ---------------- BACKTEST ----------------

st.divider()
st.subheader("📊 HISTORICAL SIGNAL BACKTEST")

st.caption(
    "Underlying-index points only. This is not an options-premium "
    "profit-and-loss backtest."
)

df["Position"] = np.where(
    bullish, 1,
    np.where(bearish, -1, 0)
)

df["Next_Return"] = df["Close"].pct_change().shift(-1)

df["Strategy_Return"] = (
    df["Position"].shift(1) * df["Next_Return"]
)

df["Equity"] = (
    1 + df["Strategy_Return"].fillna(0)
).cumprod()

trades = df[df["Position"].shift(1) != 0].copy()

wins = (
    trades["Strategy_Return"] > 0
).sum()

total = len(trades)

win_rate = (wins / total * 100) if total else 0

total_return = (df["Equity"].iloc[-2] - 1) * 100

x, y, z = st.columns(3)
x.metric("Signal Events", total)
y.metric("Winning Events", f"{win_rate:.1f}%")
z.metric("Underlying Return", f"{total_return:.2f}%")

eq_fig = go.Figure()
eq_fig.add_trace(go.Scatter(
    x=df.index,
    y=df["Equity"],
    name="Strategy Equity"
))
eq_fig.update_layout(
    height=300,
    template="plotly_dark"
)

st.plotly_chart(eq_fig, use_container_width=True)

st.caption(
    "Simplified research backtest: excludes brokerage, slippage, "
    "taxes, option time decay, volatility changes and execution delays. "
    "Past or simulated performance does not predict future results."
)

st.divider()
st.caption(
    "Gamma Blast Radar Free Edition | Experimental decision-support tool | "
    "Not a guaranteed trading system."
)
