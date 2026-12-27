
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from datetime import datetime, timezone

st.set_page_config(
    page_title="NIFTY + SENSEX Gamma Blast Radar",
    page_icon="📡",
    layout="wide"
)

st.title("📡 NIFTY + SENSEX GAMMA BLAST RADAR")
st.caption("Intraday analysis | Option-chain analysis | Historical backtesting")

st.warning(
    "This version does not connect to a guaranteed live exchange feed. "
    "Upload current market data for analysis. Demo data is simulated."
)

# --------------------------------------------------
# SETTINGS
# --------------------------------------------------

st.sidebar.header("Radar Settings")

index_name = st.sidebar.selectbox(
    "Select index",
    ["NIFTY 50", "SENSEX"]
)

source_mode = st.sidebar.radio(
    "Intraday data",
    ["Upload market CSV", "Demo mode"]
)

st.sidebar.caption(
    "CSV candles should contain Open, High, Low, Close. "
    "A Date or Datetime column is recommended."
)

# --------------------------------------------------
# DATA FUNCTIONS
# --------------------------------------------------

def normalize_columns(df):
    df = df.copy()
    df.columns = [
        str(c).strip().lower().replace(" ", "_")
        for c in df.columns
    ]
    return df


def load_candles(uploaded):
    raw = pd.read_csv(uploaded)
    raw = normalize_columns(raw)

    aliases = {
        "open": "Open",
        "high": "High",
        "low": "Low",
        "close": "Close",
        "volume": "Volume",
        "date": "Date",
        "datetime": "Date",
        "timestamp": "Date",
        "time": "Date"
    }

    raw = raw.rename(
        columns={k: v for k, v in aliases.items() if k in raw.columns}
    )

    required = ["Open", "High", "Low", "Close"]

    missing = [c for c in required if c not in raw.columns]
    if missing:
        raise ValueError(
            "Missing columns: " + ", ".join(missing)
        )

    for col in required + (["Volume"] if "Volume" in raw.columns else []):
        raw[col] = pd.to_numeric(raw[col], errors="coerce")

    if "Date" in raw.columns:
        raw["Date"] = pd.to_datetime(raw["Date"], errors="coerce")
        raw = raw.dropna(subset=["Date"])
        raw = raw.sort_values("Date").reset_index(drop=True)
    else:
        raw = raw.reset_index(drop=True)

    raw = raw.dropna(subset=required).reset_index(drop=True)

    if len(raw) < 30:
        raise ValueError("Please upload at least 30 valid candles.")

    if "Volume" not in raw.columns:
        raw["Volume"] = 0

    if (raw[required] <= 0).any().any():
        raise ValueError("OHLC prices must be positive.")

    return raw


def demo_candles():
    np.random.seed(42)
    n = 300

    base = 26000 if index_name == "NIFTY 50" else 85000
    changes = np.random.normal(0, base * 0.0008, n)
    close = base + np.cumsum(changes)

    open_price = np.roll(close, 1)
    open_price[0] = close[0]

    high = np.maximum(open_price, close) + np.random.uniform(
        base * 0.0001, base * 0.0005, n
    )
    low = np.minimum(open_price, close) - np.random.uniform(
        base * 0.0001, base * 0.0005, n
    )

    return pd.DataFrame({
        "Date": pd.date_range(
            end=datetime.now(),
            periods=n,
            freq="5min"
        ),
        "Open": open_price,
        "High": high,
        "Low": low,
        "Close": close,
        "Volume": np.random.randint(1000, 10000, n)
    })


def add_indicators(df):
    df = df.copy()

    df["EMA9"] = df["Close"].ewm(
        span=9, adjust=False
    ).mean()

    df["EMA21"] = df["Close"].ewm(
        span=21, adjust=False
    ).mean()

    delta = df["Close"].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()

    rs = gain / loss.replace(0, np.nan)
    df["RSI"] = 100 - (100 / (1 + rs))
    df["RSI"] = df["RSI"].fillna(50)

    previous_close = df["Close"].shift(1)

    tr = pd.concat([
        df["High"] - df["Low"],
        (df["High"] - previous_close).abs(),
        (df["Low"] - previous_close).abs()
    ], axis=1).max(axis=1)

    df["ATR"] = tr.rolling(14).mean()
    df["ATR"] = df["ATR"].fillna(tr)

    df["Signal"] = "WAIT"

    bullish = (
        (df["EMA9"] > df["EMA21"]) &
        (df["Close"] > df["EMA9"]) &
        (df["RSI"] >= 55) &
        (df["RSI"] <= 72)
    )

    bearish = (
        (df["EMA9"] < df["EMA21"]) &
        (df["Close"] < df["EMA9"]) &
        (df["RSI"] <= 45) &
        (df["RSI"] >= 28)
    )

    df.loc[bullish, "Signal"] = "BUY CALL"
    df.loc[bearish, "Signal"] = "BUY PUT"

    return df


def get_time_label(df):
    if "Date" not in df.columns:
        return "Timestamp unavailable"

    latest = df["Date"].iloc[-1]
    return str(latest)


# --------------------------------------------------
# INTRADAY DATA
# --------------------------------------------------

st.header("1. Intraday Radar")

if source_mode == "Upload market CSV":
    intraday_file = st.file_uploader(
        "Upload latest intraday OHLC CSV",
        type=["csv"],
        key="intraday"
    )

    if intraday_file is None:
        st.info("Upload an intraday candle CSV to start analysis.")
        st.stop()

    try:
        intraday = load_candles(intraday_file)
    except Exception as e:
        st.error(f"Intraday data error: {e}")
        st.stop()

    st.success("Uploaded market data selected.")

else:
    intraday = demo_candles()
    st.warning(
        "DEMO MODE: simulated prices and signals. "
        "Never use demo signals for real trades."
    )

df = add_indicators(intraday)

last = df.iloc[-1]
previous = df.iloc[-2]

price = float(last["Close"])
atr = float(last["ATR"])
signal = last["Signal"]

m1, m2, m3, m4 = st.columns(4)

m1.metric("Index", index_name)
m2.metric("Latest close", f"{price:,.2f}")
m3.metric("RSI", f"{last['RSI']:.1f}")
m4.metric(
    "Trend",
    "BULLISH" if last["EMA9"] > last["EMA21"] else "BEARISH"
)

st.caption("Latest candle timestamp: " + get_time_label(df))

if "Date" in df.columns:
    latest_time = df["Date"].iloc[-1]
    age_minutes = (
        pd.Timestamp.now() - latest_time
    ).total_seconds() / 60

    if age_minutes > 15:
        st.warning(
            f"Data may be stale: latest candle is approximately "
            f"{age_minutes:.0f} minutes old. Check the timestamp."
        )

# --------------------------------------------------
# SIGNAL AND RISK LEVELS
# --------------------------------------------------

st.subheader("Current signal")

if signal == "BUY CALL":
    st.success("BUY CALL conditions detected")
    stop = price - 1.5 * atr
    target1 = price + 1.5 * atr
    target2 = price + 3 * atr

elif signal == "BUY PUT":
    st.error("BUY PUT conditions detected")
    stop = price + 1.5 * atr
    target1 = price - 1.5 * atr
    target2 = price - 3 * atr

else:
    st.warning("WAIT — no qualifying entry conditions")
    stop = target1 = target2 = None

if signal != "WAIT":
    a, b, c, d = st.columns(4)
    a.metric("Index entry reference", f"{price:,.2f}")
    b.metric("Index stop reference", f"{stop:,.2f}")
    c.metric("Index target 1", f"{target1:,.2f}")
    d.metric("Index target 2", f"{target2:,.2f}")

st.caption(
    "These levels refer to the index, not the option premium. "
    "They are experimental references, not guaranteed trade instructions."
)

# --------------------------------------------------
# PRICE CHART
# --------------------------------------------------

st.subheader("Candlestick chart")

x_axis = df["Date"] if "Date" in df.columns else df.index

fig = go.Figure()

fig.add_trace(go.Candlestick(
    x=x_axis,
    open=df["Open"],
    high=df["High"],
    low=df["Low"],
    close=df["Close"],
    name="Price"
))

fig.add_trace(go.Scatter(
    x=x_axis,
    y=df["EMA9"],
    name="EMA 9"
))

fig.add_trace(go.Scatter(
    x=x_axis,
    y=df["EMA21"],
    name="EMA 21"
))

fig.update_layout(
    height=520,
    template="plotly_dark",
    xaxis_rangeslider_visible=False
)

st.plotly_chart(fig, use_container_width=True)

rsi_fig = go.Figure()
rsi_fig.add_trace(go.Scatter(
    x=x_axis,
    y=df["RSI"],
    name="RSI"
))
rsi_fig.add_hline(y=70, line_dash="dash")
rsi_fig.add_hline(y=30, line_dash="dash")
rsi_fig.update_layout(height=240, template="plotly_dark")

st.subheader("RSI")
st.plotly_chart(rsi_fig, use_container_width=True)

# --------------------------------------------------
# OPTION CHAIN
# --------------------------------------------------

st.header("2. Option Chain Analyser")

st.write(
    "Upload a normalized option-chain CSV. "
    "The analyser will shortlist contracts nearest to the index price."
)

option_file = st.file_uploader(
    "Upload option-chain CSV",
    type=["csv"],
    key="optionchain"
)

if option_file is not None:
    try:
        options = normalize_columns(pd.read_csv(option_file))

        required = ["strike", "option_type", "ltp"]
        missing = [c for c in required if c not in options.columns]

        if missing:
            st.error(
                "Required option-chain columns missing: "
                + ", ".join(missing)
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

            options["distance_from_spot"] = (
                options["strike"] - price
            ).abs()

            if signal == "BUY CALL":
                candidates = options[
                    options["option_type"].isin(["CE", "CALL"])
                ].copy()
            elif signal == "BUY PUT":
                candidates = options[
                    options["option_type"].isin(["PE", "PUT"])
                ].copy()
            else:
                candidates = options.copy()

            if "volume" in candidates.columns:
                candidates = candidates[
                    candidates["volume"].fillna(0) >= 0
                ]

            candidates = candidates.sort_values(
                "distance_from_spot"
            ).head(10)

            if candidates.empty:
                st.info("No matching option contracts found.")
            else:
                st.subheader("Nearest contract shortlist")
                st.dataframe(
                    candidates.drop(
                        columns=["distance_from_spot"]
                    ),
                    use_container_width=True
                )

                st.caption(
                    "This is a proximity shortlist, not a verified best "
                    "contract. Check expiry, bid-ask spread, liquidity "
                    "and actual market quotes before making decisions."
                )

    except Exception as e:
        st.error(f"Option-chain error: {e}")

# --------------------------------------------------
# HISTORICAL BACKTEST
# --------------------------------------------------

st.header("3. Historical Backtesting")

st.write(
    "Upload a separate historical OHLC CSV to test the strategy "
    "on past candles."
)

history_file = st.file_uploader(
    "Upload historical OHLC CSV",
    type=["csv"],
    key="history"
)

if history_file is not None:
    try:
        history = load_candles(history_file)
        history = add_indicators(history)
        backtest_source = "Uploaded historical data"
    except Exception as e:
        st.error(f"Historical data error: {e}")
        backtest_source = None
        history = None
else:
    history = df.copy()
    backtest_source = (
        "Demo data" if source_mode == "Demo mode"
        else "Intraday upload reused"
    )

if history is not None:
    st.caption("Backtest source: " + backtest_source)

    # A signal formed at one candle close is applied
    # to the following candle's return.
    history["Market_Return"] = history["Close"].pct_change()

    direction = history["Signal"].map({
        "BUY CALL": 1,
        "BUY PUT": -1,
        "WAIT": 0
    })

    history["Position"] = direction.shift(1).fillna(0)

    history["Strategy_Return"] = (
        history["Position"] * history["Market_Return"]
    )

    history["Equity"] = (
        1 + history["Strategy_Return"].fillna(0)
    ).cumprod()

    active = history[
        history["Position"] != 0
    ].copy()

    winning = (
        active["Strategy_Return"] > 0
    ).sum()

    total = len(active)
    win_rate = winning / total * 100 if total else 0

    total_return = (
        history["Equity"].iloc[-1] - 1
    ) * 100

    b1, b2, b3 = st.columns(3)
    b1.metric("Active candle returns", total)
    b2.metric("Winning percentage", f"{win_rate:.1f}%")
    b3.metric("Strategy return", f"{total_return:.2f}%")

    equity_x = (
        history["Date"] if "Date" in history.columns
        else history.index
    )

    equity_fig = go.Figure()
    equity_fig.add_trace(go.Scatter(
        x=equity_x,
        y=history["Equity"],
        name="Strategy equity"
    ))
    equity_fig.update_layout(
        height=320,
        template="plotly_dark",
        title="Historical strategy equity"
    )
    st.plotly_chart(equity_fig, use_container_width=True)

    st.download_button(
        "Download backtest results CSV",
        data=history.to_csv(index=False).encode("utf-8"),
        file_name="gamma_radar_backtest.csv",
        mime="text/csv"
    )

    st.caption(
        "This simplified backtest uses underlying index percentage "
        "returns. It is not an options-premium P&L backtest. It excludes "
        "brokerage, taxes, slippage, bid-ask spread, expiry effects, "
        "option time decay and volatility changes. It is not proof of "
        "future performance."
    )

# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()
st.caption(
    "Gamma Blast Radar | Free Edition | Experimental research tool. "
    "No guaranteed accuracy or live exchange feed."
)

# ==================================================
# 4. NSE + BSE EXCHANGE DATA CENTRE
# ==================================================

import io
import zipfile

st.divider()
st.header("4. NSE + BSE EXCHANGE DATA CENTRE")

st.info(
    "Exchange reports are downloaded from official exchange websites. "
    "This module does not claim to provide live streaming data."
)

nse_tab, bse_tab, upload_tab = st.tabs([
    "NSE Reports",
    "BSE Reports",
    "Import Exchange Files"
])

with nse_tab:
    st.subheader("National Stock Exchange")

    st.markdown(
        "[Open official NSE derivatives reports](https://www.nseindia.com/all-reports-derivatives)"
    )

    st.markdown(
        "[Open NSE option chain](https://www.nseindia.com/option-chain)"
    )

    st.write("Useful reports to download:")
    st.markdown("""
    - UDiFF Common Bhavcopy Final (ZIP)
    - Daily Settlement Prices (CSV)
    - Daily Volatility (CSV)
    - Contract Files
    """)

    st.caption(
        "Bhavcopy and settlement reports are generally end-of-day "
        "data, not live intraday candles."
    )

with bse_tab:
    st.subheader("Bombay Stock Exchange")

    st.markdown(
        "[Open official BSE derivatives option chain](https://www.bseindia.com/markets/Derivatives/DeriReports/DeriOptionchain.html)"
    )

    st.markdown(
        "[Open BSE website](https://www.bseindia.com/)"
    )

    st.write(
        "Download available derivatives reports from BSE "
        "and import them in the next tab."
    )

with upload_tab:
    st.subheader("Import official exchange reports")

    exchange = st.selectbox(
        "Select exchange",
        ["NSE", "BSE"]
    )

    report_files = st.file_uploader(
        "Upload downloaded exchange reports",
        type=["csv", "xlsx", "xls", "zip"],
        accept_multiple_files=True,
        key="exchange_reports"
    )

    if report_files:
        for uploaded_report in report_files:
            st.markdown("---")
            st.write("File:", uploaded_report.name)

            try:
                name = uploaded_report.name.lower()
                raw_bytes = uploaded_report.getvalue()

                if name.endswith(".csv"):
                    report_df = pd.read_csv(
                        io.BytesIO(raw_bytes)
                    )

                elif name.endswith(".xlsx"):
                    report_df = pd.read_excel(
                        io.BytesIO(raw_bytes)
                    )

                elif name.endswith(".xls"):
                    report_df = pd.read_excel(
                        io.BytesIO(raw_bytes),
                        engine="xlrd"
                    )

                elif name.endswith(".zip"):
                    with zipfile.ZipFile(
                        io.BytesIO(raw_bytes)
                    ) as archive:
                        csv_names = [
                            n for n in archive.namelist()
                            if n.lower().endswith(".csv")
                        ]

                        if not csv_names:
                            st.warning(
                                "No CSV file found inside this ZIP."
                            )
                            continue

                        selected_csv = st.selectbox(
                            "Select CSV inside " + uploaded_report.name,
                            csv_names,
                            key="zip_" + uploaded_report.name
                        )

                        with archive.open(selected_csv) as file:
                            report_df = pd.read_csv(file)

                else:
                    st.warning("Unsupported file format.")
                    continue

                st.success(
                    f"{exchange} report loaded: "
                    f"{len(report_df):,} rows"
                )

               
                st.write("Columns detected:")
                st.code(", ".join(map(str, report_df.columns)))

                display_df = report_df.copy()

                # Automatically filter NSE NIFTY 50 contracts
                if exchange == "NSE" and "TckrSymb" in report_df.columns:
                    symbols = (
                        report_df["TckrSymb"]
                        .astype(str)
                        .str.strip()
                        .str.upper()
                    )

                    display_df = report_df.loc[
                        symbols == "NIFTY"
                    ].copy()

                    if display_df.empty:
                        st.warning(
                            "No NIFTY contracts found in this file."
                        )
                    else:
                        st.success(
                            f"Found {len(display_df):,} NIFTY contracts."
                        )

                        numeric_fields = [
                            "StrkPric", "ClsPric", "OpnIntrst",
                            "ChngInOpnIntrst", "TtlTradgVol"
                        ]

                        for col in numeric_fields:
                            if col in display_df.columns:
                                display_df[col] = pd.to_numeric(
                                    display_df[col],
                                    errors="coerce"
                                )

                        if "OptnTp" in display_df.columns:
                            st.write(
                                "Option types:",
                                ", ".join(
                                    sorted(
                                        display_df["OptnTp"]
                                        .dropna()
                                        .astype(str)
                                        .unique()
                                    )
                                )
                            )

                        if "XpryDt" in display_df.columns:
                            st.write(
                                "Available expiries:",
                                ", ".join(
                                    sorted(
                                        display_df["XpryDt"]
                                        .dropna()
                                        .astype(str)
                                        .unique()
                                    )
                                )
                            )

                        st.subheader("NIFTY option contracts")

             
                elif exchange == "BSE":
                    symbol_col = next(
                        (
                            col for col in report_df.columns
                            if str(col).strip().lower()
                            in [
                                "tckrsymb",
                                "symbol",
                                "underlying",
                                "underlyingsymbol"
                            ]
                        ),
                        None
                    )

                    if symbol_col:
                        symbols = (
                            report_df[symbol_col]
                            .astype(str)
                            .str.strip()
                            .str.upper()
                        )

                        display_df = report_df.loc[
                            symbols.str.contains("SENSEX", na=False)
                        ].copy()

                        if display_df.empty:
                            st.warning(
                                "No SENSEX contracts found in this file."
                            )
                        else:
                            st.success(
                                f"Found {len(display_df):,} SENSEX contracts."
                            )
                            st.subheader("SENSEX option contracts")
                    else:
                        st.warning(
                            "Could not identify the SENSEX symbol column. "
                            "Please check the file columns."
                        )
                if not display_df.empty:
                    st.dataframe(
                        display_df.head(100),
                        use_container_width=True
                    )

                st.download_button(
                    "Download filtered exchange data",
                    data=display_df.to_csv(
                        index=False
                    ).encode("utf-8"),
                    file_name="filtered_exchange_data.csv",
                    mime="text/csv",
                    key="preview_" + uploaded_report.name
                )

            except Exception as e:
                st.error(
                    f"Could not read exchange report: {e}"
                )

