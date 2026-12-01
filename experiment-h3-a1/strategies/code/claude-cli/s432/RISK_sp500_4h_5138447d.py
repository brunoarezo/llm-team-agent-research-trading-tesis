import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_window": (5, 40, "int"),
    "vol_lookback": (80, 600, "int"),
    "vol_pct": (40, 80, "float"),
    "trend_len": (20, 250, "int"),
}


def indicators(df, vol_window, vol_lookback, vol_pct, trend_len):
    close = df["close"]

    log_ret = np.log(close / close.shift(1))
    realized_vol = log_ret.rolling(window=vol_window).std()

    vol_rank = realized_vol.rolling(window=vol_lookback).apply(
        lambda x: pd.Series(x).rank(pct=True).iloc[-1], raw=False
    )

    sma_trend = close.rolling(window=trend_len).mean()

    out = pd.DataFrame(index=df.index)
    out["realized_vol"] = realized_vol
    out["vol_rank_pct"] = vol_rank * 100.0
    out["sma_trend"] = sma_trend
    out["close"] = close
    return out


def generate_signals(df, vol_window, vol_lookback, vol_pct, trend_len):
    ind = indicators(df, vol_window, vol_lookback, vol_pct, trend_len)

    close = df["close"]
    vol_rank_pct = ind["vol_rank_pct"]
    sma_trend = ind["sma_trend"]

    low_vol = vol_rank_pct < vol_pct
    high_vol = vol_rank_pct >= vol_pct

    above_trend = close > sma_trend
    below_trend = close < sma_trend

    valid = vol_rank_pct.notna() & sma_trend.notna()

    entries = (low_vol & above_trend & valid).fillna(False)
    exits = (high_vol | below_trend) & valid
    exits = exits.fillna(False)

    return entries, exits