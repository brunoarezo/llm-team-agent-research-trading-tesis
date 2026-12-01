import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ma_len": (10, 120, "int"),
    "vol_lookback": (10, 100, "int"),
    "quiet_pct": (0.2, 0.7, "float"),
    "exit_ma": (5, 40, "int"),
}


def indicators(df, ma_len, vol_lookback, quiet_pct, exit_ma):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    sma_trend = close.rolling(ma_len, min_periods=ma_len).mean()
    sma_exit = close.rolling(exit_ma, min_periods=exit_ma).mean()

    vol_sma = volume.rolling(vol_lookback, min_periods=vol_lookback).mean()
    act = volume / vol_sma.replace(0, np.nan)

    quiet_thresh = act.rolling(250, min_periods=30).quantile(quiet_pct)

    act_median = act.rolling(vol_lookback, min_periods=vol_lookback).median()
    loud_ratio = act / act_median.replace(0, np.nan)

    rng = (high - low).replace(0, np.nan)
    close_pos = (close - low) / rng

    out = pd.DataFrame(index=df.index)
    out["sma_trend"] = sma_trend
    out["sma_exit"] = sma_exit
    out["act"] = act
    out["quiet_thresh"] = quiet_thresh
    out["loud_ratio"] = loud_ratio
    out["close_pos"] = close_pos
    return out


def generate_signals(df, ma_len, vol_lookback, quiet_pct, exit_ma):
    ind = indicators(df, ma_len, vol_lookback, quiet_pct, exit_ma)
    close = df["close"]

    trend_up = close > ind["sma_trend"]
    quiet_tape = ind["act"] < ind["quiet_thresh"]
    strong_close = ind["close_pos"] > 0.5

    entries = (trend_up & quiet_tape & strong_close).fillna(False)

    exit_trend = close < ind["sma_exit"]
    loud_now = ind["loud_ratio"] > 2.0
    loud_two_bars = loud_now & loud_now.shift(1).fillna(False)

    exits = (exit_trend | loud_two_bars).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits