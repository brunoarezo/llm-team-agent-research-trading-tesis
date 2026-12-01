import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_lookback": (15, 150, "int"),
    "vol_pct_max": (0.2, 0.7, "float"),
    "trend_len": (50, 350, "int"),
    "hold_bars": (10, 80, "int"),
}


def _realized_vol(close, vol_lookback):
    log_ret = np.log(close / close.shift(1))
    return log_ret.rolling(vol_lookback).std()


def indicators(df, vol_lookback, vol_pct_max, trend_len, hold_bars):
    close = df["close"]

    sma_trend = close.rolling(trend_len).mean()
    realized_vol = _realized_vol(close, vol_lookback)
    vol_percentile = realized_vol.rolling(500, min_periods=vol_lookback).rank(pct=True)

    out = pd.DataFrame(index=df.index)
    out["sma_trend"] = sma_trend
    out["realized_vol"] = realized_vol
    out["vol_percentile"] = vol_percentile
    out["uptrend"] = close > sma_trend
    out["vol_sleeping"] = vol_percentile < vol_pct_max
    out["vol_expensive"] = vol_percentile > 0.85
    return out


def generate_signals(df, vol_lookback, vol_pct_max, trend_len, hold_bars):
    close = df["close"]
    ind = indicators(df, vol_lookback, vol_pct_max, trend_len, hold_bars)

    uptrend = ind["uptrend"].fillna(False)
    vol_sleeping = ind["vol_sleeping"].fillna(False)
    vol_expensive = ind["vol_expensive"].fillna(False)

    raw_entry = uptrend & vol_sleeping

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    uptrend_arr = uptrend.to_numpy()
    vol_expensive_arr = vol_expensive.to_numpy()
    raw_entry_arr = raw_entry.to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if raw_entry_arr[i]:
                entries_arr[i] = True
                in_position = True
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            exit_now = (
                bars_in_trade >= hold_bars
                or vol_expensive_arr[i]
                or not uptrend_arr[i]
            )
            if exit_now:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits