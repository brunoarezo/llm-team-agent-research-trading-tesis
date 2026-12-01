import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "rsi_period": (7, 21, "int"),
    "rsi_entry": (15.0, 35.0, "float"),
    "rsi_exit": (45.0, 65.0, "float"),
    "ma_period": (30, 80, "int"),
    "sd_mult": (1.2, 3.0, "float"),
}


def _rsi(close, period):
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    rsi = rsi.fillna(50.0)
    return rsi


def indicators(df, rsi_period, rsi_entry, rsi_exit, ma_period, sd_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    rsi = _rsi(close, rsi_period)

    ma = close.rolling(ma_period, min_periods=ma_period).mean()
    sd = close.rolling(ma_period, min_periods=ma_period).std(ddof=0)

    lower_band = ma - sd_mult * sd
    stop_band = ma - (sd_mult + 2.0) * sd

    z_score = (close - ma) / sd.replace(0.0, np.nan)

    bar_range = high - low
    avg_range_prev3 = bar_range.shift(1).rolling(3, min_periods=3).mean()

    out = pd.DataFrame(index=df.index)
    out["rsi"] = rsi
    out["ma"] = ma
    out["sd"] = sd
    out["lower_band"] = lower_band
    out["stop_band"] = stop_band
    out["z_score"] = z_score
    out["bar_range"] = bar_range
    out["avg_range_prev3"] = avg_range_prev3
    return out


def generate_signals(df, rsi_period, rsi_entry, rsi_exit, ma_period, sd_mult):
    close = df["close"]
    ind = indicators(df, rsi_period, rsi_entry, rsi_exit, ma_period, sd_mult)

    rsi = ind["rsi"]
    ma = ind["ma"]
    lower_band = ind["lower_band"]
    stop_band = ind["stop_band"]
    bar_range = ind["bar_range"]
    avg_range_prev3 = ind["avg_range_prev3"]

    valid = ma.notna() & avg_range_prev3.notna()

    entry_cond = (
        (rsi < rsi_entry)
        & (close < lower_band)
        & (bar_range < avg_range_prev3)
        & valid
    )
    entries = entry_cond.fillna(False)

    exit_signal_cond = (rsi > rsi_exit) | (close >= ma)
    stop_loss_cond = (close < stop_band) & valid
    exit_cond = (exit_signal_cond | stop_loss_cond).fillna(False)

    max_hold = 40
    entries_arr = entries.to_numpy()
    exit_cond_arr = exit_cond.to_numpy()
    n = len(df)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0
    for i in range(n):
        if in_position:
            bars_held += 1
            if exit_cond_arr[i] or bars_held >= max_hold:
                exits_arr[i] = True
                in_position = False
                bars_held = 0
        if not in_position and entries_arr[i]:
            in_position = True
            bars_held = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits