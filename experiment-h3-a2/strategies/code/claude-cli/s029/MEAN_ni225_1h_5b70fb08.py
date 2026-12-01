import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_ret": (2, 12, "int"),
    "n_atr": (5, 30, "int"),
    "k": (1.0, 4.0, "float"),
    "start_hour": (0, 23, "int"),
    "hold_bars": (4, 48, "int"),
}


def indicators(df, n_ret, n_atr, k, start_hour, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=n_atr, min_periods=n_atr).mean()

    ret_n = close - close.shift(n_ret)
    r = ret_n / atr.replace(0, np.nan)

    rng = (high - low).replace(0, np.nan)
    intrabar_pos = (close - low) / rng

    hour = pd.Series(df.index.hour, index=df.index)
    window_end = (start_hour + 6) % 24
    if window_end > start_hour:
        in_window = (hour >= start_hour) & (hour < window_end)
    else:
        in_window = (hour >= start_hour) | (hour < window_end)

    out = pd.DataFrame(
        {
            "tr": tr,
            "atr": atr,
            "ret_n": ret_n,
            "r": r,
            "intrabar_pos": intrabar_pos,
            "hour": hour,
            "in_window": in_window.astype(float),
            "k_threshold": pd.Series(-k, index=df.index),
            "hold_bars_param": pd.Series(float(hold_bars), index=df.index),
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_ret, n_atr, k, start_hour, hold_bars):
    ind = indicators(df, n_ret, n_atr, k, start_hour, hold_bars)

    r = ind["r"]
    atr = ind["atr"]
    intrabar_pos = ind["intrabar_pos"]
    in_window = ind["in_window"] > 0.5

    entry_cond = (r < -k) & in_window & (intrabar_pos > 0.5)
    entry_cond = entry_cond.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = df["close"].values
    entry_cond_vals = entry_cond.values
    r_vals = r.values
    atr_vals = atr.values

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            exit_signal = False

            c = close_vals[i]
            if not np.isnan(c) and not np.isnan(entry_price) and not np.isnan(entry_atr):
                if c > entry_price + 0.5 * entry_atr:
                    exit_signal = True

            rv = r_vals[i]
            if not np.isnan(rv) and rv > 0:
                exit_signal = True

            if bars_held >= hold_bars:
                exit_signal = True

            if exit_signal:
                exits.iloc[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan
                bars_held = 0
        else:
            if entry_cond_vals[i] and not np.isnan(atr_vals[i]) and atr_vals[i] > 0:
                entries.iloc[i] = True
                in_position = True
                entry_price = close_vals[i]
                entry_atr = atr_vals[i]
                bars_held = 0

    return entries, exits