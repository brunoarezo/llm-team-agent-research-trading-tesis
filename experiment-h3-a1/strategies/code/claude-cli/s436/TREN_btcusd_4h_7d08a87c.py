import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "trend_len": (20, 140, "int"),
    "dip_atr_min": (0.3, 2.0, "float"),
    "dip_atr_max": (2.0, 6.0, "float"),
    "time_stop": (5, 50, "int"),
}


def indicators(df, trend_len, dip_atr_min, dip_atr_max, time_stop):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_trend = close.rolling(trend_len).mean()

    prev_high = high.shift(1)
    prev_low = low.shift(1)

    tr = pd.concat([
        high - low,
        (high - close.shift(1)).abs(),
        (low - close.shift(1)).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(14).mean()

    # Rolling max of high over trend_len bars (using only past+current data)
    roll_max = high.rolling(trend_len).max()

    # bar index (within window) where that max occurred, computed causally
    def argmax_recent(arr):
        if np.all(np.isnan(arr)):
            return np.nan
        return float(len(arr) - 1 - np.nanargmax(arr))

    bars_since_max = high.rolling(trend_len).apply(argmax_recent, raw=True)

    dip_atr = (roll_max - close) / atr.replace(0, np.nan)

    # rolling min over the same trend_len window (proxy for pullback low)
    roll_min = low.rolling(trend_len).min()

    volume_ticks = df["volume"]
    # max volume within trend_len window up to current bar (causal)
    roll_max_vol = volume_ticks.rolling(trend_len).max()

    out = pd.DataFrame({
        "sma_trend": sma_trend,
        "atr": atr,
        "roll_max": roll_max,
        "bars_since_max": bars_since_max,
        "dip_atr": dip_atr,
        "roll_min": roll_min,
        "prev_high": prev_high,
        "prev_low": prev_low,
        "volume": volume_ticks,
        "roll_max_vol": roll_max_vol,
    }, index=df.index)

    return out


def generate_signals(df, trend_len, dip_atr_min, dip_atr_max, time_stop):
    close = df["close"]
    ind = indicators(df, trend_len, dip_atr_min, dip_atr_max, time_stop)

    uptrend = (close > ind["sma_trend"]) & (ind["bars_since_max"] <= trend_len / 3.0)

    dip_ok = (ind["dip_atr"] >= dip_atr_min) & (ind["dip_atr"] <= dip_atr_max)

    # volume of current bar lower than the max volume seen within the window
    vol_calm = ind["volume"] < ind["roll_max_vol"]

    trigger = close > ind["prev_high"]

    entries = (uptrend & dip_ok & vol_calm & trigger).fillna(False)

    # exits: close above roll_max (prior to pullback), or close below roll_min (trend invalidation)
    exit_cond = (close > ind["roll_max"]) | (close < ind["roll_min"])
    exit_cond = exit_cond.fillna(False)

    # time stop: track bars since entry
    entries_arr = entries.to_numpy()
    exit_arr = exit_cond.to_numpy()
    n = len(df)
    exits_out = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_pos = 0
    for i in range(n):
        if in_position:
            bars_in_pos += 1
            if exit_arr[i] or bars_in_pos >= time_stop:
                exits_out[i] = True
                in_position = False
                bars_in_pos = 0
        if not in_position and entries_arr[i]:
            in_position = True
            bars_in_pos = 0

    exits = pd.Series(exits_out, index=df.index)

    return entries, exits