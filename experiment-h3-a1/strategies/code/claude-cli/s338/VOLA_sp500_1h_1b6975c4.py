import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_atr": (5, 30, "int"),
    "k_rango": (1.2, 3.0, "float"),
    "rec_min": (0.3, 0.7, "float"),
    "hold_max": (3, 30, "int"),
    "stop_atr": (0.3, 2.5, "float"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, n_atr, k_rango, rec_min, hold_max, stop_atr):
    tr = _true_range(df)
    atr = tr.rolling(window=n_atr, min_periods=n_atr).mean()

    rango = df["high"] - df["low"]
    rango_ratio = rango / atr

    rango_safe = rango.replace(0, np.nan)
    recuperacion = (df["close"] - df["low"]) / rango_safe

    bajista = (df["close"] < df["open"]).astype(float)

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr"] = atr
    out["rango"] = rango
    out["rango_ratio"] = rango_ratio
    out["recuperacion"] = recuperacion
    out["bajista"] = bajista
    return out


def generate_signals(df, n_atr, k_rango, rec_min, hold_max, stop_atr):
    ind = indicators(df, n_atr, k_rango, rec_min, hold_max, stop_atr)

    atr = ind["atr"]
    rango_ratio = ind["rango_ratio"]
    recuperacion = ind["recuperacion"]

    cond_rango = rango_ratio > k_rango
    cond_bajista = df["close"] < df["open"]
    cond_recuperacion = df["close"] > (df["low"] + rec_min * (df["high"] - df["low"]))

    entries = (cond_rango & cond_bajista & cond_recuperacion).fillna(False)

    n = len(df)
    close = df["close"].to_numpy()
    high = df["high"].to_numpy()
    low = df["low"].to_numpy()
    atr_arr = atr.to_numpy()
    entries_arr = entries.to_numpy()

    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    entry_high = np.nan
    entry_low = np.nan
    entry_atr = np.nan
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            stop_level = entry_low - stop_atr * entry_atr if not np.isnan(entry_atr) else np.nan

            hit_target = close[i] > entry_high
            hit_time = bars_held >= hold_max
            hit_stop = (not np.isnan(stop_level)) and (close[i] < stop_level)

            if hit_target or hit_time or hit_stop:
                exits[i] = True
                in_position = False
                entry_idx = -1

        if (not in_position) and entries_arr[i]:
            in_position = True
            entry_idx = i
            entry_high = high[i]
            entry_low = low[i]
            entry_atr = atr_arr[i]
            bars_held = 0

    exits_series = pd.Series(exits, index=df.index)
    entries_series = pd.Series(entries_arr, index=df.index)

    return entries_series, exits_series