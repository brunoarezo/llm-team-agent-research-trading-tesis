import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (14, 20, "int"),
    "hora_salida": (10, 16, "int"),
    "rango_max": (0.5, 3.0, "float"),
    "atr_n": (5, 30, "int"),
    "hold_max": (6, 20, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, hora_entrada, hora_salida, rango_max, atr_n, hold_max):
    tr = _true_range(df)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    bar_range = df["high"] - df["low"]
    range_ratio = bar_range / atr.replace(0, np.nan)

    hour = pd.Series(df.index.hour, index=df.index)
    day = pd.Series(df.index.date, index=df.index)
    prev_hour = hour.shift(1)
    prev_day = day.shift(1)

    is_entry_window = (hour >= hora_entrada) & ((prev_hour < hora_entrada) | (day != prev_day))
    is_exit_window = (hour >= hora_salida) & ((prev_hour < hora_salida) | (day != prev_day))

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["range_ratio"] = range_ratio
    out["is_entry_window"] = is_entry_window
    out["is_exit_window"] = is_exit_window
    return out


def generate_signals(df, hora_entrada, hora_salida, rango_max, atr_n, hold_max):
    ind = indicators(df, hora_entrada, hora_salida, rango_max, atr_n, hold_max)

    no_dislocation = ind["range_ratio"] < rango_max
    entries = (ind["is_entry_window"] & no_dislocation).fillna(False).astype(bool)

    n = len(df)
    idx_arr = np.arange(n)
    entry_idx = pd.Series(np.where(entries, idx_arr, np.nan), index=df.index).ffill()
    bars_since_entry = idx_arr - entry_idx.values
    exit_by_hold = pd.Series(bars_since_entry >= hold_max, index=df.index) & entry_idx.notna()

    exits = (ind["is_exit_window"] | exit_by_hold).fillna(False).astype(bool)

    return entries, exits