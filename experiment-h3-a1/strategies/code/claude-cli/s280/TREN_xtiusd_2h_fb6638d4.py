import pandas as pd
import numpy as np

PARAM_SPACE = {
    "don_n": (10, 60, "int"),
    "vol_n": (10, 60, "int"),
    "vol_mult": (1.0, 3.0, "float"),
    "salida_n": (5, 30, "int"),
    "stop_atr": (1.5, 6.0, "float"),
}


def indicators(df, don_n, vol_n, vol_mult, salida_n, stop_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    donchian_high_prev = high.rolling(don_n).max().shift(1)
    donchian_low_exit_prev = low.rolling(salida_n).min().shift(1)

    vol_avg_prev = volume.rolling(vol_n).mean().shift(1)
    vol_ratio = volume / vol_avg_prev

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(14).mean()

    out = pd.DataFrame(index=df.index)
    out["donchian_high_prev"] = donchian_high_prev
    out["donchian_low_exit_prev"] = donchian_low_exit_prev
    out["vol_avg_prev"] = vol_avg_prev
    out["vol_ratio"] = vol_ratio
    out["atr14"] = atr14
    return out


def generate_signals(df, don_n, vol_n, vol_mult, salida_n, stop_atr):
    ind = indicators(df, don_n, vol_n, vol_mult, salida_n, stop_atr)
    close = df["close"]

    breakout = close > ind["donchian_high_prev"]
    activity_ok = ind["vol_ratio"] > vol_mult
    entries = (breakout & activity_ok).fillna(False)

    exit_low = close < ind["donchian_low_exit_prev"]

    in_position = False
    running_high = np.nan
    exits = pd.Series(False, index=df.index)

    close_vals = close.values
    atr_vals = ind["atr14"].values
    exit_low_vals = exit_low.values
    entries_vals = entries.values

    for i in range(len(df)):
        if in_position:
            if not np.isnan(close_vals[i]) and close_vals[i] > running_high:
                running_high = close_vals[i]

            atr_stop_hit = False
            if not np.isnan(atr_vals[i]) and not np.isnan(running_high):
                atr_stop_hit = close_vals[i] < (running_high - stop_atr * atr_vals[i])

            if exit_low_vals[i] or atr_stop_hit:
                exits.iloc[i] = True
                in_position = False
                running_high = np.nan
        else:
            if entries_vals[i]:
                in_position = True
                running_high = close_vals[i]

    return entries, exits