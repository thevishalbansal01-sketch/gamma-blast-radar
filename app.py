import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime, date
from scanner_core import normalize_option_chain, build_signal, black_scholes_gamma, backtest_from_candles

st.set_page_config(page_title="Gamma Blast Radar", page_icon="⚡", layout="wide")
st.title("⚡ Gamma Blast Radar")
st.caption("NIFTY 50 + SENSEX | Exchange-file mode | CALL / PUT / WAIT")

st.warning(
    "Free exchange data is not a guaranteed live API. This build does not scrape NSE/BSE pages or "
    "pretend delayed/historical files are live. Upload an official exchange CSV/XLSX to analyze it. "
    "Signals are research indicators, not guaranteed trade calls."
)

with st.sidebar:
    st.header("Market")
    market = st.selectbox("Choose index", ["NIFTY", "SENSEX"])
    st.markdown("**Official exchange pages**")
    st.link_button("NSE Option Chain", "https://www.nseindia.com/option-chain")
    st.link_button("NSE Derivatives Reports", "https://www.nseindia.com/all-reports-derivatives")
    st.link_button("BSE SENSEX Option Chain", "https://www.bseindia.com/markets/Derivatives/DeriReports/DeriOptionchain.html")
    st.markdown("---")
    st.caption("Use files downloaded from the relevant exchange. Do not upload broker passwords, API secrets or access tokens.")

tab1, tab2, tab3 = st.tabs(["Option-chain radar", "Backtesting", "How to use"])

with tab1:
    st.subheader(f"{market} option-chain analysis")
    uploaded = st.file_uploader("Upload official option-chain CSV or Excel file", type=["csv", "xlsx", "xls"], key="chain")
    spot = st.number_input("Underlying spot price (from the same exchange snapshot)", min_value=0.0, value=0.0, step=10.0)
    expiry_days = st.number_input("Days to expiry (approx.)", min_value=0.0, max_value=365.0, value=3.0, step=1.0)
    if uploaded is not None:
        try:
            raw = pd.read_csv(uploaded) if uploaded.name.lower().endswith(".csv") else pd.read_excel(uploaded)
            chain = normalize_option_chain(raw)
            if chain.empty:
                st.error("Could not identify option-chain rows. Check the column mapping guidance in the How to use tab.")
            else:
                st.success(f"Loaded {len(chain)} option rows from {uploaded.name}.")
                st.dataframe(chain.head(30), use_container_width=True)
                if spot <= 0:
                    st.info("Enter the underlying spot price to calculate moneyness and strike selection.")
                else:
                    result = build_signal(chain, spot=spot, expiry_days=expiry_days)
                    c1, c2, c3 = st.columns(3)
                    c1.metric("Signal", result["signal"])
                    c2.metric("Confidence score", f'{result["score"]:.0f}/100')
                    c3.metric("Suggested strike", result.get("strike", "—"))
                    st.write("**Reasoning**")
                    for reason in result["reasons"]:
                        st.write(f"• {reason}")
                    if result["signal"] != "WAIT":
                        st.write({
                            "Option type": result["option_type"],
                            "Entry reference": "Use current traded premium; upload must include LTP/last price for an actual premium entry.",
                            "Underlying invalidation": result["invalidation"],
                            "Underlying targets": result["targets"],
                            "Suggested strike": result["strike"],
                            "Estimated Gamma (if IV available)": result.get("gamma", None)
                        })
                    else:
                        st.info("No sufficiently confirmed setup. Do not force a trade.")
        except Exception as e:
            st.error(f"File could not be processed: {e}")
    else:
        st.info("No market data loaded. Download an official exchange report/option-chain file and upload it here. The radar will not invent a live signal.")

with tab2:
    st.subheader("Historical backtest")
    st.write("Upload an underlying candle CSV with columns such as Date, Open, High, Low, Close. The backtest evaluates a transparent EMA + RSI trend-following baseline; it is not a historical option-premium backtest.")
    candles_file = st.file_uploader("Upload NIFTY or SENSEX historical candles CSV", type=["csv"], key="candles")
    if candles_file:
        try:
            candles = pd.read_csv(candles_file)
            stats, trades = backtest_from_candles(candles)
            if trades.empty:
                st.info("Not enough candle history to produce trades.")
            else:
                a,b,c,d = st.columns(4)
                a.metric("Trades", stats["trades"])
                b.metric("Win rate", f'{stats["win_rate"]:.1f}%')
                c.metric("Net points", f'{stats["net_points"]:.1f}')
                d.metric("Max drawdown (points)", f'{stats["max_drawdown"]:.1f}')
                st.dataframe(trades, use_container_width=True)
                st.caption("Backtest ignores brokerage, slippage, taxes, option IV changes and execution delays. Results are not predictive.")
        except Exception as e:
            st.error(f"Backtest file error: {e}")

with tab3:
    st.subheader("Simplest Android setup")
    st.markdown("""
1. On GitHub, open your existing private repository: `vishalbansal444777-create/nifty-gamma-blast-radar`.
2. Replace `app.py`, `scanner_core.py`, and `requirements.txt` with the files in this package. Add `README.md`.
3. Open [Streamlit Community Cloud](https://share.streamlit.io/), sign in with the GitHub account already linked, and choose **Create app**.
4. Select repository `vishalbansal444777-create/nifty-gamma-blast-radar`, branch `main`, main file `app.py`.
5. Deploy. Open the resulting `*.streamlit.app` link on Android and use **Add to Home screen** in Chrome.
6. For updates, commit changed files to GitHub; Streamlit redeploys from the repository.
""")
    st.markdown("### Exchange data limitations")
    st.markdown("""
- NSE provides public option-chain and derivatives-report pages, but does not promise an unrestricted free public API for continuous automated extraction.
- BSE provides public option-chain/report pages; an unrestricted free continuous API should not be assumed.
- This first version uses official exchange files/pages and manual file upload. It intentionally avoids scraping, login-cookie workarounds and unofficial endpoints.
- A true unattended live radar requires an exchange-authorized data feed or a broker API whose terms permit this use.
""")
    st.markdown("### Expected columns")
    st.code("underlying, expiry, strike, option_type (CE/PE), ltp, oi, change_oi, volume, iv, delta, gamma")
    st.write("The parser also recognizes common NSE/BSE labels such as `CALLS`, `PUTS`, `OI`, `CHNG IN OI`, `VOLUME`, `IV`, `LTP`, `STRIKE PRICE` where possible.")
