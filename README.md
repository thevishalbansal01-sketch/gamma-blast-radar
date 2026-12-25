# NIFTY + SENSEX Gamma Blast Radar

This is a starter dashboard for analyzing exchange-provided option-chain files and historical candles.

## Important data limitation
This build intentionally does **not** scrape NSE/BSE websites, bypass anti-bot controls, or claim to provide live exchange feeds. Public exchange pages are not equivalent to unrestricted, free streaming APIs. The app accepts official CSV/XLSX files that you download and upload.

Official sources:
- NSE option chain: https://www.nseindia.com/option-chain
- NSE derivatives reports: https://www.nseindia.com/all-reports-derivatives
- BSE SENSEX option chain: https://www.bseindia.com/markets/Derivatives/DeriReports/DeriOptionchain.html
- SEBI exchange data directory: https://www.sebi.gov.in/curation/equity_derivatives.html

## Files
- `app.py`: Streamlit dashboard
- `scanner_core.py`: normalization, transparent signal scoring, gamma estimate, candle backtest
- `requirements.txt`: Python dependencies

## Deploy on Streamlit Community Cloud
1. Upload/replace these files in your GitHub repository root.
2. Go to https://share.streamlit.io/
3. Create app using your repository, branch `main`, and main file `app.py`.
4. Deploy and open the generated `*.streamlit.app` URL on Android Chrome.
5. Chrome menu > Add to Home screen.

## Supported normalized option-chain columns
`strike`, `option_type` (`CE`/`PE`), `ltp`, `oi`, `change_oi`, `volume`, `iv`, `delta`, `gamma`.
Some common exchange labels are recognized, but official export formats may change. If a file cannot be parsed, use a cleaned CSV with the normalized column names above.

## Signal caution
The score is an experimental heuristic, not a statistically validated probability. The output does not guarantee profitable trades. Underlying targets are simple reference distances, not option-premium targets. Backtesting is a simple underlying-price EMA/RSI baseline and excludes costs, slippage, option Greeks changes and execution constraints. Validate with out-of-sample data and paper trading before risking capital.
