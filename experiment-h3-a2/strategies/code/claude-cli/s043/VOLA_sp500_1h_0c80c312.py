import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_entrada": (12, 20, "int"),
    "hora_salida": (0, 8, "int"),
    "atr_n": (5, 30, "int"),
    "lookback": (20, 120, "int"),
    "vol_max": (0.8, 2.5, "float"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, hora_entrada, hora_salida, atr_n, lookback, vol_max):
    tr = _true_range(df)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    atr_median = atr.rolling(lookback, min_periods=lookback).median()
    ratio = atr / atr_median

    is_friday = pd.Series(df.index.dayofweek == 4, index=df.index)
    is_monday = pd.Series(df.index.dayofweek == 0, index=df.index)
    hour = pd.Series(df.index.hour, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr"] = atr
    out["atr_median"] = atr_median
    out["atr_ratio"] = ratio
    out["is_friday_entry_hour"] = is_friday & (hour == hora_entrada)
    out["is_monday_exit_hour"] = is_monday & (hour == hora_salida)
    return out


def generate_signals(df, hora_entrada, hora_salida, atr_n, lookback, vol_max):
    ind = indicators(df, hora_entrada, hora_salida, atr_n, lookback, vol_max)

    # Todo se calcula con barras cerradas: desplazamos una barra el ratio de volatilidad.
    ratio_shifted = ind["atr_ratio"].shift(1)

    is_friday_entry_hour = ind["is_friday_entry_hour"]
    is_monday_exit_hour = ind["is_monday_exit_hour"]

    vol_ok = ratio_shifted <= vol_max

    entries = (is_friday_entry_hour & vol_ok).fillna(False)

    hold_max = 24 * 4  # tope de barras horarias por si el lunes no trae la hora exacta (festivo, DST, gap de datos)

    entries_vals = entries.to_numpy()
    exit_hour_vals = is_monday_exit_hour.to_numpy()
    n = len(df)
    exits_vals = np.zeros(n, dtype=bool)

    in_position = False
    bars_since_entry = 0

    for i in range(n):
        if in_position:
            bars_since_entry += 1
            if exit_hour_vals[i] or bars_since_entry >= hold_max:
                exits_vals[i] = True
                in_position = False
                bars_since_entry = 0
                continue

        if entries_vals[i]:
            in_position = True
            bars_since_entry = 0

    exits = pd.Series(exits_vals, index=df.index)

    return entries, exits