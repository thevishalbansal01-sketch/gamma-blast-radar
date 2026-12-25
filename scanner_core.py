import numpy as np
import pandas as pd
from math import log, sqrt, exp, pi
from statistics import NormalDist

ALIASES = {
    "strike": ["strike", "strike price", "strike_price", "strprc"],
    "option_type": ["option_type", "type", "instrument", "cp", "right"],
    "ltp": ["ltp", "last price", "last traded price", "last", "close"],
    "oi": ["oi", "open interest", "open_int", "open interest contracts"],
    "change_oi": ["change_oi", "chng in oi", "change in oi", "chg in oi", "oi change"],
    "volume": ["volume", "traded volume", "no. of contracts", "contracts"],
    "iv": ["iv", "implied volatility", "implied vol"],
    "delta": ["delta"],
    "gamma": ["gamma"],
    "expiry": ["expiry", "expiry date", "expiration"],
    "underlying": ["underlying", "symbol", "index"],
}

def _norm(s):
    return str(s).strip().lower().replace("_", " ").replace("-", " ")

def normalize_option_chain(df):
    if df is None or df.empty:
        return pd.DataFrame()
    x = df.copy()
    x.columns = [_norm(c) for c in x.columns]
    rename = {}
    for target, names in ALIASES.items():
        for col in x.columns:
            if col in [_norm(n) for n in names]:
                rename[col] = target
                break
    x = x.rename(columns=rename)
    # NSE combined option-chain exports sometimes use CALLS/PUTS grouped columns.
    # This version supports normalized one-row-per-contract exports and common flat CSVs.
    if "strike" not in x.columns:
        return pd.DataFrame()
    if "option_type" not in x.columns:
        # infer CE/PE from symbol/instrument column if possible
        for col in x.columns:
            vals = x[col].astype(str).str.upper()
            if vals.str.contains(r"\b(CE|PE)\b", regex=True).any():
                x["option_type"] = vals.str.extract(r"\b(CE|PE)\b", expand=False)
                break
    if "option_type" not in x.columns:
        return pd.DataFrame()
    x["option_type"] = x["option_type"].astype(str).str.upper().str.extract(r"(CE|PE|CALL|PUT)", expand=False)
    x["option_type"] = x["option_type"].replace({"CALL":"CE", "PUT":"PE"})
    for c in ["strike", "ltp", "oi", "change_oi", "volume", "iv", "delta", "gamma"]:
        if c not in x.columns:
            x[c] = np.nan
        x[c] = pd.to_numeric(x[c].astype(str).str.replace(",", "", regex=False).str.replace("%", "", regex=False), errors="coerce")
    x = x.dropna(subset=["strike", "option_type"])
    x = x[x["option_type"].isin(["CE", "PE"])]
    for c in ["oi", "change_oi", "volume"]:
        x[c] = x[c].fillna(0)
    return x.sort_values(["strike", "option_type"]).reset_index(drop=True)

def black_scholes_gamma(spot, strike, iv_percent, days, rate=0.06):
    if not all(np.isfinite(v) for v in [spot, strike, iv_percent, days]) or min(spot, strike, iv_percent) <= 0 or days <= 0:
        return np.nan
    sigma = iv_percent / 100.0
    t = days / 365.0
    d1 = (log(spot / strike) + (rate + 0.5*sigma*sigma)*t) / (sigma*sqrt(t))
    pdf = exp(-0.5*d1*d1) / sqrt(2*pi)
    return pdf / (spot*sigma*sqrt(t))

def build_signal(chain, spot, expiry_days=3):
    df = chain.copy()
    df = df[df["strike"].notna()]
    if df.empty or spot <= 0:
        return {"signal":"WAIT","score":0,"reasons":["Missing usable option-chain data or spot price."]}
    near = df[df["strike"].between(spot*0.97, spot*1.03)].copy()
    if near.empty:
        near = df.iloc[(df["strike"]-spot).abs().argsort()[:12]].copy()
    ce = near[near.option_type=="CE"]
    pe = near[near.option_type=="PE"]
    call_oi = float(ce.oi.sum()); put_oi = float(pe.oi.sum())
    call_chg = float(ce.change_oi.sum()); put_chg = float(pe.change_oi.sum())
    call_vol = float(ce.volume.sum()); put_vol = float(pe.volume.sum())
    pcr = put_oi / call_oi if call_oi > 0 else np.nan
    # Score components are deliberately transparent and bounded.
    bull = 0.0; bear = 0.0; reasons=[]
    if put_chg > call_chg and put_chg > 0: bull += 22; reasons.append("Near-spot put OI addition exceeds call OI addition.")
    if call_chg > put_chg and call_chg > 0: bear += 22; reasons.append("Near-spot call OI addition exceeds put OI addition.")
    if call_vol > put_vol * 1.15: bull += 18; reasons.append("Call volume is materially higher than put volume.")
    if put_vol > call_vol * 1.15: bear += 18; reasons.append("Put volume is materially higher than call volume.")
    if np.isfinite(pcr):
        if pcr > 1.15: bull += 12; reasons.append("Near-spot PCR is above 1.15.")
        elif pcr < 0.85: bear += 12; reasons.append("Near-spot PCR is below 0.85.")
    # Gamma concentration weighted by OI and volume, if supplied or computable.
    for side, frame in [("CE", ce), ("PE", pe)]:
        if frame.empty: continue
        g = frame["gamma"].copy()
        missing = g.isna()
        if missing.any():
            calc = frame.loc[missing].apply(lambda r: black_scholes_gamma(spot, r["strike"], r["iv"], expiry_days), axis=1)
            g.loc[missing] = calc
        weighted = float((g.fillna(0) * frame.oi.clip(lower=0)).sum())
        if side=="CE": bull += min(18, weighted*1e-5)
        else: bear += min(18, weighted*1e-5)
    total = max(bull, bear)
    gap = abs(bull-bear)
    if total >= 38 and gap >= 12:
        signal = "BUY CALL" if bull > bear else "BUY PUT"
        score = min(85, 45 + gap*0.8)
        chosen = ce if signal=="BUY CALL" else pe
        if not chosen.empty:
            chosen = chosen.copy()
            chosen["distance"] = (chosen.strike-spot).abs()
            strike = float(chosen.sort_values("distance").iloc[0].strike)
        else: strike = None
    else:
        signal = "WAIT"; score = min(60, total)
        reasons.append("Confirmation threshold not met; avoid forcing a trade.")
        strike = None
    # Underlying reference levels are volatility-neutral placeholders, not option premium targets.
    step = max(spot*0.0025, 25 if spot > 10000 else 10)
    if signal == "BUY CALL":
        invalidation = round(spot-step, 2); targets = [round(spot+step,2), round(spot+2*step,2), round(spot+3*step,2)]
    elif signal == "BUY PUT":
        invalidation = round(spot+step, 2); targets = [round(spot-step,2), round(spot-2*step,2), round(spot-3*step,2)]
    else:
        invalidation = None; targets = []
    gamma_val = None
    if strike is not None:
        row = chosen.iloc[(chosen.strike-strike).abs().argmin()]
        gamma_val = row.gamma if pd.notna(row.gamma) else black_scholes_gamma(spot, strike, row.iv, expiry_days)
    return {"signal":signal,"score":float(score),"strike":strike,"option_type":"CE" if signal=="BUY CALL" else ("PE" if signal=="BUY PUT" else None),
            "reasons":reasons or ["No clear positioning/volume imbalance."],"invalidation":invalidation,"targets":targets,"gamma":gamma_val}

def backtest_from_candles(df):
    x = df.copy()
    x.columns = [_norm(c) for c in x.columns]
    close_col = next((c for c in ["close","closing price","ltp"] if c in x.columns), None)
    if close_col is None:
        raise ValueError("A Close column is required.")
    close = pd.to_numeric(x[close_col].astype(str).str.replace(",","",regex=False), errors="coerce")
    x["close"] = close
    x = x.dropna(subset=["close"]).reset_index(drop=True)
    if len(x) < 60:
        return {"trades":0,"win_rate":0,"net_points":0,"max_drawdown":0}, pd.DataFrame()
    x["ema_fast"] = x.close.ewm(span=9, adjust=False).mean()
    x["ema_slow"] = x.close.ewm(span=21, adjust=False).mean()
    delta = x.close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    x["rsi"] = 100 - (100/(1+rs))
    x["signal"] = np.where((x.ema_fast>x.ema_slow)&(x.rsi>50),1,np.where((x.ema_fast<x.ema_slow)&(x.rsi<50),-1,0))
    x["position"] = pd.Series(x.signal).shift(1).fillna(0)
    x["ret_points"] = x.position * x.close.diff().fillna(0)
    x["equity"] = x.ret_points.cumsum()
    # Trades are contiguous nonzero directional runs.
    rows=[]; start=None; side=0; entry=0
    for i in range(1,len(x)):
        p=int(x.position.iloc[i])
        if side==0 and p!=0:
            side=p; start=i; entry=float(x.close.iloc[i-1])
        elif side!=0 and (p!=side or i==len(x)-1):
            exit_i=i
            exit_price=float(x.close.iloc[i-1])
            pnl=(exit_price-entry)*side
            rows.append({"entry_row":start,"exit_row":exit_i-1,"side":"LONG" if side==1 else "SHORT","entry":entry,"exit":exit_price,"points":pnl})
            side=0
    trades=pd.DataFrame(rows)
    net=float(trades.points.sum()) if not trades.empty else 0.0
    wins=int((trades.points>0).sum()) if not trades.empty else 0
    peak=x.equity.cummax()
    dd=float((peak-x.equity).max()) if len(x) else 0.0
    return {"trades":len(trades),"win_rate":100*wins/len(trades) if len(trades) else 0,"net_points":net,"max_drawdown":dd}, trades
