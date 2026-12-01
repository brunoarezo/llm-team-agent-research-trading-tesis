import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k_sigma": (1.0, 3.5, "float"),
    "lookback": (20, 150, "int"),
    "mult_vol": (1.2, 4.0, "float"),
    "hold_max": (3, 15, "int"),
}


def indicators(df, k_sigma, lookback, mult_vol, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    ret = close.pct_change()

    # Desviación típica de retornos de las lookback barras previas,
    # calculada solo con información anterior a la barra actual.
    ret_std_prev = ret.shift(1).rolling(window=lookback, min_periods=lookback).std()

    # Media de volumen de las lookback barras previas (sin la actual).
    vol_mean_prev = volume.shift(1).rolling(window=lookback, min_periods=lookback).mean()

    rng = (high - low).replace(0, np.nan)
    close_pos_in_range = (close - low) / rng

    threshold = -k_sigma * ret_std_prev
    vol_ratio = volume / vol_mean_prev

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["ret_std_prev"] = ret_std_prev
    out["threshold"] = threshold
    out["vol_mean_prev"] = vol_mean_prev
    out["vol_ratio"] = vol_ratio
    out["close_pos_in_range"] = close_pos_in_range
    out["hold_max"] = hold_max
    return out


def generate_signals(df, k_sigma, lookback, mult_vol, hold_max):
    ind = indicators(df, k_sigma, lookback, mult_vol, hold_max)
    high = df["high"]

    cond_drop = ind["ret"] < ind["threshold"]
    cond_vol = ind["vol_ratio"] > mult_vol
    cond_close_low = ind["close_pos_in_range"] < (1.0 / 3.0)

    entry_signal = (cond_drop & cond_vol & cond_close_low).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_high = np.nan

    for i in range(n):
        if not in_position:
            if entry_signal.iloc[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_high = high.iloc[i]
        else:
            bars_held = i - entry_idx
            if df["close"].iloc[i] > entry_high:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_high = np.nan
            elif bars_held >= hold_max:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_high = np.nan

    return entries, exits