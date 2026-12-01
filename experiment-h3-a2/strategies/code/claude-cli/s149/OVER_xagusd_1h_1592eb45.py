import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (10, 23, "int"),
    "hora_salida": (2, 12, "int"),
    "atr_n": (5, 30, "int"),
    "tp_atr": (1.0, 5.0, "float"),
    "vol_lookback": (10, 40, "int"),
}


def indicators(df, hora_entrada, hora_salida, atr_n, tp_atr, vol_lookback):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()

    range_actual = high - low
    hour = pd.Series(df.index.hour, index=df.index)

    vol_median_hour = pd.Series(index=df.index, dtype=float)
    for h in range(24):
        mask = (hour == h).values
        if mask.any():
            sub = volume[mask]
            med = sub.shift(1).rolling(window=vol_lookback, min_periods=vol_lookback).median()
            vol_median_hour.loc[mask] = med.values

    out = pd.DataFrame(
        {
            "atr": atr,
            "range_actual": range_actual,
            "vol_median_hour": vol_median_hour,
            "hour": hour,
            "vol_minus_median": volume - vol_median_hour,
            "range_minus_atr": range_actual - atr,
        },
        index=df.index,
    )
    return out


def generate_signals(df, hora_entrada, hora_salida, atr_n, tp_atr, vol_lookback):
    ind = indicators(df, hora_entrada, hora_salida, atr_n, tp_atr, vol_lookback)

    hour = ind["hour"].values
    close = df["close"].values
    volume = df["volume"].values
    atr = ind["atr"].values
    range_actual = ind["range_actual"].values
    vol_median = ind["vol_median_hour"].values

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan
    tp_target_atr = np.nan

    for i in range(n):
        h = hour[i]
        if not in_position:
            if h == hora_entrada:
                cond_vol = (not np.isnan(vol_median[i])) and (volume[i] < vol_median[i])
                cond_range = (not np.isnan(atr[i])) and (range_actual[i] < atr[i])
                if cond_vol and cond_range:
                    entries[i] = True
                    in_position = True
                    entry_price = close[i]
                    tp_target_atr = atr[i]
        else:
            hit_tp = False
            if not np.isnan(tp_target_atr):
                if (close[i] - entry_price) >= tp_atr * tp_target_atr:
                    hit_tp = True
            forced = (h == hora_salida)
            if hit_tp or forced:
                exits[i] = True
                in_position = False
                entry_price = np.nan
                tp_target_atr = np.nan

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s