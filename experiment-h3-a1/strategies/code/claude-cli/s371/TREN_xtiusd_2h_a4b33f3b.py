import numpy as np
import pandas as pd

PARAM_SPACE = {
    "mom_n": (5, 40, "int"),
    "vol_n": (5, 40, "int"),
    "m_in": (0.3, 2.5, "float"),
    "ma_trend": (20, 150, "int"),
    "vol_cap": (1.5, 5.0, "float"),
}


def indicators(df, mom_n, vol_n, m_in, ma_trend, vol_cap):
    close = df["close"]

    returns = close.pct_change()
    vol = returns.rolling(vol_n).std()

    momentum_raw = close - close.shift(mom_n)
    denom = vol * np.sqrt(mom_n)
    denom = denom.replace(0.0, np.nan)
    m = momentum_raw / denom

    sma_trend = close.rolling(ma_trend).mean()

    vol_avg_long = vol.rolling(10 * vol_n).mean()
    vol_ratio = vol / vol_avg_long

    m_out = -m_in

    out = pd.DataFrame(index=df.index)
    out["momentum_norm"] = m
    out["sma_trend"] = sma_trend
    out["vol"] = vol
    out["vol_avg_long"] = vol_avg_long
    out["vol_ratio"] = vol_ratio
    out["vol_cap_level"] = vol_cap
    out["m_in_level"] = m_in
    out["m_out_level"] = m_out

    return out


def generate_signals(df, mom_n, vol_n, m_in, ma_trend, vol_cap):
    close = df["close"]
    ind = indicators(df, mom_n, vol_n, m_in, ma_trend, vol_cap)

    m = ind["momentum_norm"]
    sma_trend = ind["sma_trend"]
    vol_ratio = ind["vol_ratio"]
    m_out = -m_in

    valid = m.notna() & sma_trend.notna() & vol_ratio.notna()

    cond_momentum = m > m_in
    cond_trend = close > sma_trend
    cond_vol_ok = vol_ratio <= vol_cap

    entries = valid & cond_momentum & cond_trend & cond_vol_ok

    cond_momentum_lost = m < m_out
    cond_trend_broken = close <= sma_trend
    exits = valid & (cond_momentum_lost | cond_trend_broken)

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits