import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_entrada": (0, 4, "int"),
    "n_filtro": (10, 60, "int"),
    "filtro_k": (0.0, 2.0, "float"),
    "hold_bars": (3, 30, "int"),
}


def indicators(df, dia_entrada, n_filtro, filtro_k, hold_bars):
    close = df["close"]
    sma = close.rolling(window=n_filtro, min_periods=n_filtro).mean()
    std = close.rolling(window=n_filtro, min_periods=n_filtro).std()
    upper_band = sma + filtro_k * std

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["std"] = std
    out["upper_band"] = upper_band
    out["weekday"] = df.index.dayofweek
    return out


def generate_signals(df, dia_entrada, n_filtro, filtro_k, hold_bars):
    close = df["close"]
    sma = close.rolling(window=n_filtro, min_periods=n_filtro).mean()
    std = close.rolling(window=n_filtro, min_periods=n_filtro).std()
    upper_band = sma + filtro_k * std

    weekday = df.index.dayofweek
    is_target_day = pd.Series(weekday == dia_entrada, index=df.index)
    below_band = close < upper_band

    raw_entry = (is_target_day & below_band).fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    raw_entry_vals = raw_entry.to_numpy()

    in_position = False
    bars_since_entry = 0

    for i in range(n):
        if in_position:
            bars_since_entry += 1
            if bars_since_entry >= hold_bars:
                exits[i] = True
                in_position = False
                bars_since_entry = 0
        else:
            if raw_entry_vals[i]:
                entries[i] = True
                in_position = True
                bars_since_entry = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits