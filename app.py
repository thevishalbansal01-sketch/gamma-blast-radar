import io
import zipfile
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="NIFTY + SENSEX Gamma Blast Radar",
    page_icon="📡",
    layout="wide",
)

st.title("📡 NIFTY + SENSEX GAMMA BLAST RADAR")
st.caption("Free research dashboard | Exchange-file analysis | Experimental signals")

st.warning(
    "This app does NOT have a guaranteed live NSE/BSE feed. "
    "A page refresh does not download fresh exchange data. "
    "Use only current, permitted market-data files. Demo data is simulated."
)

# -------------------------------------------------------------------
# HELPERS
# -------------------------------------------------------------------

def normalize_columns(frame):
    frame = frame.copy()
    frame.columns = [
        str(col).strip().lower().replace(" ", "_").replace("-", "_")
        for col in frame.columns
    ]
    return frame


def first_column(frame, candidates):
    lookup = {str(c).strip().lower(): c for c in frame.columns}
    for candidate in candidates:
        if candidate.lower() in lookup:
            return lookup[candidate.lower()]
    return None


def load_candles(uploaded_file):
    raw = normalize_columns(pd.read_csv(uploaded_file))
    aliases = {
        "open": "Open",
        "high": "High",
        "low": "Low",
        "close": "Close",
        "volume": "Volume",
        "date": "Date",
        "datetime": "Date",
        "timestamp": "Date",
        "time": "Date",
    }
    raw = raw.rename(
        columns={key: value for key, value in aliases.items()
                 if key in raw.columns}
    )
    required = ["Open", "High", "Low", "Close"]
    missing = [col for col in required if col not in raw.columns]
    if missing:
        raise ValueError("Missing OHLC columns: " + ", ".join(missing))

    for col in required + (["Volume"] if "Volume" in raw.columns else []):
        raw[col] = pd.to_numeric(raw[col], errors="coerce")

    if "Date" in raw.columns:
        raw["Date"] = pd.to_datetime(raw["Date"], errors="coerce")
        raw = raw.dropna(subset=["Date"]).sort_values("Date")

    raw = raw.dropna(subset=required).reset_index(drop=True)
    if len(raw) < 30:
        raise ValueError("At least 30 valid candles are required.")
    if (raw[required] <= 0).any().any():
        raise ValueError("OHLC prices must be positive.")
    if "Volume" not in raw.columns:
        raw["Volume"] = 0
    return raw


def make_demo_candles(index_name):
    rng = np.random.default_rng(42)
    count = 300
    base = 26000 if index_name == "NIFTY 50" else 85000
    close = base + np.cumsum(rng.normal(0, base * 0.0008, count))
    open_price = np.roll(close, 1)
    open_price[0] = close[0]
    high = np.maximum(open_price, close) + rng.uniform(
        base * 0.0001, base * 0.0005, count
    )
    low = np.minimum(open_price, close) - rng.uniform(
        base * 0.0001, base * 0.0005, count
    )
    return pd.DataFrame({
        "Date": pd.date_range(end=pd.Timestamp.now(), periods=count, freq="5min"),
        "Open": open_price,
        "High": high,
        "Low": low,
        "Close": close,
        "Volume": rng.integers(1000, 10000, count),
    })


def add_indicators(frame):
    frame = frame.copy()
    frame["EMA9"] = frame["Close"].ewm(span=9, adjust=False).mean()
    frame["EMA21"] = frame["Close"].ewm(span=21, adjust=False).mean()

    delta = frame["Close"].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    frame["RSI"] = (100 - (100 / (1 + rs))).fillna(50)

    prev_close = frame["Close"].shift(1)
    true_range = pd.concat([
        frame["High"] - frame["Low"],
        (frame["High"] - prev_close).abs(),
        (frame["Low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    frame["ATR"] = true_range.rolling(14).mean().fillna(true_range)

    frame["Signal"] = "WAIT"
    bullish = (
        (frame["EMA9"] > frame["EMA21"])
        & (frame["Close"] > frame["EMA9"])
        & frame["RSI"].between(55, 72)
    )
    bearish = (
        (frame["EMA9"] < frame["EMA21"])
        & (frame["Close"] < frame["EMA9"])
        & frame["RSI"].between(28, 45)
    )
    frame.loc[bullish, "Signal"] = "BUY CALL"
    frame.loc[bearish, "Signal"] = "BUY PUT"
    return frame


def read_exchange_file(uploaded_file):
    name = uploaded_file.name.lower()
    content = uploaded_file.getvalue()

    if name.endswith(".csv"):
        return pd.read_csv(io.BytesIO(content), low_memory=False)
    if name.endswith(".xlsx"):
        return pd.read_excel(io.BytesIO(content))
    if name.endswith(".xls"):
        return pd.read_excel(io.BytesIO(content), engine="xlrd")
    if name.endswith(".zip"):
        with zipfile.ZipFile(io.BytesIO(content)) as archive:
            csv_names = [
                item for item in archive.namelist()
                if item.lower().endswith(".csv")
            ]
            if not csv_names:
                raise ValueError("ZIP archive contains no CSV file.")
            chosen = csv_names[0]
            with archive.open(chosen) as csv_file:
                return pd.read_csv(csv_file, low_memory=False)
    raise ValueError("Unsupported file type.")


def convert_nse_bhavcopy(frame):
    """Convert NSE UDiFF FO bhavcopy rows to the app's option-chain layout."""
    data = frame.copy()
    needed = ["TckrSymb", "StrkPric", "OptnTp", "ClsPric"]
    if not all(col in data.columns for col in needed):
        return None, "This does not look like an NSE UDiFF derivatives bhavcopy."

    symbol = data["TckrSymb"].astype(str).str.strip().str.upper()
    data = data.loc[symbol == "NIFTY"].copy()
    if data.empty:
        return None, "No NIFTY rows were found in this NSE file."

    out = pd.DataFrame({
        "strike": pd.to_numeric(data["StrkPric"], errors="coerce"),
        "option_type": data["OptnTp"].astype(str).str.upper(),
        "ltp": pd.to_numeric(data["ClsPric"], errors="coerce"),
    })

    mappings = {
        "oi": "OpnIntrst",
        "oi_change": "ChngInOpnIntrst",
        "volume": "TtlTradgVol",
        "expiry": "XpryDt",
        "underlying_price": "UndrlygPric",
        "symbol": "FinInstrmNm",
    }
    for target, source in mappings.items():
        if source in data.columns:
            out[target] = data[source].values

    for col in ["oi", "oi_change", "volume", "underlying_price"]:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")

    out = out[out["option_type"].isin(["CE", "PE"])]
    out = out.dropna(subset=["strike", "ltp"])
    return out.reset_index(drop=True), "NSE NIFTY bhavcopy rows converted."


def convert_bse_option_file(frame):
    """Best-effort mapping for a BSE market-data file, not contract masters."""
    data = normalize_columns(frame)
    strike_col = first_column(data, ["strike", "strike_price", "strkprc", "strk_prc"])
    type_col = first_column(data, ["option_type", "optn_tp", "cp_type", "right", "ce_pe"])
    ltp_col = first_column(data, ["ltp", "last_price", "close", "clsprc", "close_price"])
    if not all([strike_col, type_col, ltp_col]):
        return None, (
            "This BSE file does not contain recognizable strike, option-type "
            "and price columns. A contract master is not an option-chain quote file."
        )

    out = pd.DataFrame({
        "strike": pd.to_numeric(data[strike_col], errors="coerce"),
        "option_type": data[type_col].astype(str).str.upper().str.strip(),
        "ltp": pd.to_numeric(data[ltp_col], errors="coerce"),
    })
    aliases = {
        "oi": ["oi", "open_interest", "opn_intrst", "openinterest"],
        "oi_change": ["oi_change", "change_in_oi", "chnginopn_intrst"],
        "volume": ["volume", "traded_qty", "total_traded_qty", "ttltradgvol"],
        "expiry": ["expiry", "expiry_date", "xprydt"],
        "underlying_price": ["underlying_price", "underlyingvalue", "spot"],
    }
    for target, candidates in aliases.items():
        source = first_column(data, candidates)
        if source:
            out[target] = data[source].values

    out = out[out["option_type"].isin(["CE", "PE", "CALL", "PUT"])]
    out = out.dropna(subset=["strike", "ltp"])
    return out.reset_index(drop=True), "BSE option-chain rows converted."


def show_option_analysis(options, spot, source_label):
    st.caption(source_label)
    if options is None or options.empty:
        st.info("No usable option-chain rows are available.")
        return

    data = options.copy()
    for col in ["strike", "ltp", "oi", "oi_change", "volume", "iv", "gamma"]:
        if col in data.columns:
            data[col] = pd.to_numeric(data[col], errors="coerce")

    data["option_type"] = data["option_type"].astype(str).str.upper()
    data["distance_from_spot"] = (data["strike"] - spot).abs()
    data = data[data["option_type"].isin(["CE", "PE", "CALL", "PUT"])]

    if "expiry" in data.columns:
        expiries = sorted(data["expiry"].dropna().astype(str).unique())
        if expiries:
            expiry_choice = st.selectbox(
                "Filter expiry",
                ["All available"] + expiries,
                key="chain_expiry_" + source_label[:20].replace(" ", "_"),
            )
            if expiry_choice != "All available":
                data = data[data["expiry"].astype(str) == expiry_choice]

    calls = data[data["option_type"].isin(["CE", "CALL"])]
    puts = data[data["option_type"].isin(["PE", "PUT"])]

    c1, c2 = st.columns(2)
    call_oi = calls["oi"].sum() if "oi" in calls else np.nan
    put_oi = puts["oi"].sum() if "oi" in puts else np.nan
    c1.metric("Total Call OI", f"{call_oi:,.0f}" if pd.notna(call_oi) else "Not supplied")
    c2.metric("Total Put OI", f"{put_oi:,.0f}" if pd.notna(put_oi) else "Not supplied")

    if pd.notna(call_oi) and call_oi > 0:
        pcr = put_oi / call_oi if pd.notna(put_oi) else np.nan
        st.metric("Put / Call OI ratio", f"{pcr:.2f}" if pd.notna(pcr) else "Not available")

    st.subheader("Nearest strikes")
    st.dataframe(
        data.sort_values("distance_from_spot").head(30).drop(
            columns=["distance_from_spot"], errors="ignore"
        ),
        use_container_width=True,
    )

    if "oi" in data.columns:
        pivot = data.pivot_table(
            index="strike", columns="option_type", values="oi",
            aggfunc="sum", fill_value=0
        ).sort_index()
        if not pivot.empty:
            fig = go.Figure()
            for col in pivot.columns:
                fig.add_trace(go.Bar(x=pivot.index, y=pivot[col], name=str(col)))
            fig.update_layout(
                barmode="group", height=380, template="plotly_dark",
                title="Open Interest by strike (uploaded snapshot/report)",
                xaxis_title="Strike",
                yaxis_title="Open Interest",
            )
            st.plotly_chart(fig, use_container_width=True)

    st.caption(
        "OI/PCR describe the uploaded snapshot only. They do not reveal dealer "
        "gamma positioning by themselves. No Greeks are invented or inferred."
    )


# -------------------------------------------------------------------
# SIDEBAR / INDEX DATA
# -------------------------------------------------------------------

st.sidebar.header("Radar Settings")
index_name = st.sidebar.selectbox("Select index", ["NIFTY 50", "SENSEX"])
source_mode = st.sidebar.radio("Intraday price data", ["Upload market CSV", "Demo mode"])
st.sidebar.caption("CSV candles require Open, High, Low, Close; Date is recommended.")

st.sidebar.info(
    "A 60-second page refresh cannot create a live feed. This free version "
    "analyses data you upload; refresh only reruns the app."
)

# -------------------------------------------------------------------
# 1. INTRADAY RADAR
# -------------------------------------------------------------------

st.header("1. Intraday Radar")

if source_mode == "Upload market CSV":
    candle_file = st.file_uploader(
        "Upload current index OHLC candle CSV",
        type=["csv"],
        key="intraday_csv",
    )
    if candle_file is None:
        st.info("Upload a candle CSV to calculate an index signal.")
        st.stop()
    try:
        candles = load_candles(candle_file)
        source_label = "Uploaded candles"
    except Exception as exc:
        st.error(f"Could not read candle file: {exc}")
        st.stop()
else:
    candles = make_demo_candles(index_name)
    source_label = "SIMULATED DEMO DATA — NOT FOR TRADING"
    st.warning("Demo mode uses invented prices and signals. Do not trade from demo mode.")

df = add_indicators(candles)
last = df.iloc[-1]
spot = float(last["Close"])
atr = float(last["ATR"])
signal = str(last["Signal"])

m1, m2, m3, m4 = st.columns(4)
m1.metric("Selected index", index_name)
m2.metric("Latest index close", f"{spot:,.2f}")
m3.metric("RSI", f"{last['RSI']:.1f}")
m4.metric("Trend", "BULLISH" if last["EMA9"] > last["EMA21"] else "BEARISH")

if "Date" in df.columns:
    latest_stamp = pd.Timestamp(df["Date"].iloc[-1])
    st.caption(f"Latest candle timestamp: {latest_stamp}")
    now = pd.Timestamp.now()
    if latest_stamp.tzinfo is not None:
        now = now.tz_localize(latest_stamp.tzinfo)
    age = max(0, (now - latest_stamp).total_seconds() / 60)
    if age > 15:
        st.warning(f"Uploaded candle data is about {age:.0f} minutes old. Treat the signal as stale.")
else:
    st.warning("No timestamp in candle file; data freshness cannot be checked.")

st.subheader("Experimental price signal")
if source_label.startswith("SIMULATED"):
    st.warning(f"DEMO RESULT: {signal} — simulated only.")
elif signal == "BUY CALL":
    st.success("BUY CALL candidate — price conditions only; not an options-chain confirmation.")
elif signal == "BUY PUT":
    st.error("BUY PUT candidate — price conditions only; not an options-chain confirmation.")
else:
    st.info("WAIT — no qualifying price conditions.")

if signal != "WAIT":
    if signal == "BUY CALL":
        stop, target1, target2 = spot - 1.5 * atr, spot + 1.5 * atr, spot + 3 * atr
    else:
        stop, target1, target2 = spot + 1.5 * atr, spot - 1.5 * atr, spot - 3 * atr
    a, b, c, d = st.columns(4)
    a.metric("Index reference", f"{spot:,.2f}")
    b.metric("Index stop reference", f"{stop:,.2f}")
    c.metric("Index target 1", f"{target1:,.2f}")
    d.metric("Index target 2", f"{target2:,.2f}")
st.caption(
    "Levels are for the index, not option premium. This EMA/RSI/ATR model is "
    "experimental and does not calculate a probability of success."
)

chart_x = df["Date"] if "Date" in df.columns else df.index
price_chart = go.Figure()
price_chart.add_trace(go.Candlestick(
    x=chart_x, open=df["Open"], high=df["High"], low=df["Low"],
    close=df["Close"], name="Index"
))
price_chart.add_trace(go.Scatter(x=chart_x, y=df["EMA9"], name="EMA 9"))
price_chart.add_trace(go.Scatter(x=chart_x, y=df["EMA21"], name="EMA 21"))
price_chart.update_layout(
    height=500, template="plotly_dark", xaxis_rangeslider_visible=False,
    title=f"{index_name} price and moving averages",
)
st.plotly_chart(price_chart, use_container_width=True)

rsi_chart = go.Figure()
rsi_chart.add_trace(go.Scatter(x=chart_x, y=df["RSI"], name="RSI"))
rsi_chart.add_hline(y=70, line_dash="dash")
rsi_chart.add_hline(y=30, line_dash="dash")
rsi_chart.update_layout(height=240, template="plotly_dark", title="RSI")
st.plotly_chart(rsi_chart, use_container_width=True)

# -------------------------------------------------------------------
# 2. OPTION CHAIN ANALYSER
# -------------------------------------------------------------------

st.header("2. Option Chain Analyser")
st.write(
    "Upload a normalized option-chain CSV, or use the NSE UDiFF derivatives "
    "bhavcopy converter in the Exchange Data Centre below."
)

option_file = st.file_uploader(
    "Upload normalized option-chain CSV",
    type=["csv"],
    key="normalized_option_chain",
)
if option_file is not None:
    try:
        chain = normalize_columns(pd.read_csv(option_file))
        required = ["strike", "option_type", "ltp"]
        missing = [col for col in required if col not in chain.columns]
        if missing:
            st.error("Required columns missing: " + ", ".join(missing))
        else:
            show_option_analysis(chain, spot, "User-uploaded option-chain CSV")
    except Exception as exc:
        st.error(f"Option-chain file error: {exc}")

# -------------------------------------------------------------------
# 3. HISTORICAL BACKTEST
# -------------------------------------------------------------------

st.header("3. Historical Backtesting")
history_file = st.file_uploader(
    "Upload historical index OHLC CSV",
    type=["csv"],
    key="historical_ohlc",
)
if history_file is not None:
    try:
        history = add_indicators(load_candles(history_file))
        history["Market_Return"] = history["Close"].pct_change()
        positions = history["Signal"].map({
            "BUY CALL": 1, "BUY PUT": -1, "WAIT": 0
        }).shift(1).fillna(0)
        history["Strategy_Return"] = positions * history["Market_Return"]
        history["Equity"] = (1 + history["Strategy_Return"].fillna(0)).cumprod()
        active = history[positions != 0]
        win_rate = (
            (active["Strategy_Return"] > 0).mean() * 100
            if not active.empty else 0
        )
        total_return = (history["Equity"].iloc[-1] - 1) * 100
        b1, b2, b3 = st.columns(3)
        b1.metric("Active candle returns", len(active))
        b2.metric("Winning percentage", f"{win_rate:.1f}%")
        b3.metric("Strategy return", f"{total_return:.2f}%")
        equity_x = history["Date"] if "Date" in history.columns else history.index
        equity_chart = go.Figure()
        equity_chart.add_trace(go.Scatter(
            x=equity_x, y=history["Equity"], name="Strategy equity"
        ))
        equity_chart.update_layout(
            height=320, template="plotly_dark", title="Simplified index backtest"
        )
        st.plotly_chart(equity_chart, use_container_width=True)
        st.download_button(
            "Download backtest results",
            data=history.to_csv(index=False).encode("utf-8"),
            file_name="gamma_radar_backtest.csv",
            mime="text/csv",
        )
        st.warning(
            "This is an underlying-index return test, NOT options-premium P&L. "
            "It excludes brokerage, taxes, slippage, bid-ask spread, time decay, "
            "volatility changes and expiry effects. It is not proof of future results."
        )
    except Exception as exc:
        st.error(f"Backtest error: {exc}")
else:
    st.info("Upload historical candles to run the backtest. Demo candles are not a valid historical test.")

# -------------------------------------------------------------------
# 4. EXCHANGE DATA CENTRE
# -------------------------------------------------------------------

st.divider()
st.header("4. NSE + BSE Exchange Data Centre")
st.info(
    "This module reads files you download from the exchanges. It does not "
    "scrape exchange websites or claim a live feed."
)

nse_tab, bse_tab, import_tab = st.tabs([
    "NSE Reports", "BSE Reports", "Import Exchange Files"
])

with nse_tab:
    st.subheader("National Stock Exchange")
    st.markdown("[Official NSE derivatives reports](https://www.nseindia.com/all-reports-derivatives)")
    st.markdown("[Official NSE option chain](https://www.nseindia.com/option-chain)")
    st.write(
        "For end-of-day derivatives analysis, download the UDiFF Common "
        "Bhavcopy Final ZIP. It includes contract prices, OI and volume fields "
        "for the trading date; it is not a live intraday feed."
    )

with bse_tab:
    st.subheader("BSE")
    st.markdown("[Official BSE derivatives option chain](https://www.bseindia.com/markets/Derivatives/DeriReports/DeriOptionchain.html)")
    st.markdown("[Official BSE website](https://www.bseindia.com/)")
    st.write(
        "The BSE_EQD_CONTRACT_abr file you tested is a contract master. "
        "It identifies contracts but does not provide current option LTP, OI "
        "or volume. Upload a BSE market-data/option-chain report for analysis."
    )

with import_tab:
    st.subheader("Import NSE or BSE files")
    exchange_choice = st.selectbox("Select exchange for uploaded file", ["NSE", "BSE"])
    exchange_files = st.file_uploader(
        "Upload CSV, XLSX, XLS or ZIP exchange report",
        type=["csv", "xlsx", "xls", "zip"],
        accept_multiple_files=True,
        key="exchange_uploads",
    )

    if exchange_files:
        for uploaded in exchange_files:
            st.markdown("---")
            st.write(f"**File:** {uploaded.name}")
            try:
                report = read_exchange_file(uploaded)
                st.success(f"Loaded {len(report):,} rows and {len(report.columns):,} columns.")
                st.write("Detected columns:")
                st.code(", ".join(map(str, report.columns)))

                if exchange_choice == "NSE":
                    if "TckrSymb" in report.columns:
                        symbols = report["TckrSymb"].astype(str).str.strip().str.upper()
                        filtered = report.loc[symbols == "NIFTY"].copy()
                        if filtered.empty:
                            st.warning("No NIFTY contracts found in this file.")
                        else:
                            st.success(f"Found {len(filtered):,} NIFTY rows.")
                            st.dataframe(filtered.head(100), use_container_width=True)
                            converted, message = convert_nse_bhavcopy(report)
                            st.info(message)
                            if converted is not None and not converted.empty:
                                st.subheader("Converted NIFTY option-chain data")
                                st.dataframe(converted.head(100), use_container_width=True)
                                st.download_button(
                                    "Download normalized NIFTY option-chain CSV",
                                    data=converted.to_csv(index=False).encode("utf-8"),
                                    file_name="nifty_option_chain_normalized.csv",
                                    mime="text/csv",
                                    key="nse_norm_" + uploaded.name,
                                )
                                st.subheader("NIFTY OI analysis")
                                show_option_analysis(converted, spot, "Converted from NSE bhavcopy (end-of-day)")
                    else:
                        st.warning("No TckrSymb column found. This may not be an NSE UDiFF FO bhavcopy.")

                else:
                    norm = normalize_columns(report)
                    symbol_col = first_column(
                        norm,
                        ["tckrsymb", "symbol", "underlying", "underlying_symbol",
                         "underlyingsymbol", "security_name", "scrip_name",
                         "instrument_name", "contract_name"],
                    )
                    if symbol_col:
                        mask = norm[symbol_col].astype(str).str.upper().str.contains("SENSEX", na=False)
                        filtered_norm = norm.loc[mask].copy()
                        if filtered_norm.empty:
                            st.warning("No SENSEX contracts found in the detected symbol column.")
                        else:
                            st.success(f"Found {len(filtered_norm):,} SENSEX rows.")
                            st.dataframe(filtered_norm.head(100), use_container_width=True)
                            converted, message = convert_bse_option_file(filtered_norm)
                            st.info(message)
                            if converted is not None and not converted.empty:
                                st.subheader("Converted SENSEX option-chain data")
                                st.dataframe(converted.head(100), use_container_width=True)
                                st.download_button(
                                    "Download normalized SENSEX option-chain CSV",
                                    data=converted.to_csv(index=False).encode("utf-8"),
                                    file_name="sensex_option_chain_normalized.csv",
                                    mime="text/csv",
                                    key="bse_norm_" + uploaded.name,
                                )
                                st.subheader("SENSEX OI analysis")
                                show_option_analysis(converted, spot, "Converted from BSE uploaded market-data report")
                    else:
                        st.warning(
                            "Could not identify a SENSEX symbol column. "
                            "The contract-master file may use a different schema."
                        )

                st.download_button(
                    "Download uploaded report preview",
                    data=report.head(1000).to_csv(index=False).encode("utf-8"),
                    file_name="exchange_report_preview.csv",
                    mime="text/csv",
                    key="raw_preview_" + uploaded.name,
                )
            except Exception as exc:
                st.error(f"Could not process {uploaded.name}: {exc}")

st.divider()
st.caption(
    "Gamma Blast Radar | Free Edition | Research and education only. "
    "Signals are experimental, not guaranteed. Never trade solely from this app."
)
