import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k": (2, 8, "int"),
    "r": (5, 30, "int"),
    "contraccion": (0.5, 1.0, "float"),
    "ma_n": (10, 60, "int"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, k, r, contraccion, ma_n, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    rng = high - low

    # Media móvil de referencia
    ma = close.rolling(ma_n, min_periods=ma_n).mean()

    # Cierres consecutivos a la baja: cuenta racha actual
    down = (close < close.shift(1)).astype(int)
    # racha de barras consecutivas con cierre bajista (incluye la actual)
    streak = down.groupby((down == 0).cumsum()).cumsum()

    # rango medio de las últimas k barras (incluye la actual)
    rango_k = rng.rolling(k, min_periods=k).mean()

    # rango medio de las r barras previas a esas k (shift k para no solapar)
    rango_r = rng.shift(k).rolling(r, min_periods=r).mean()

    ratio_rango = rango_k / rango_r

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["streak_bajista"] = streak
    out["rango_k"] = rango_k
    out["rango_r_prev"] = rango_r
    out["ratio_rango"] = ratio_rango
    out["descuento_vs_ma"] = close - ma
    return out


def generate_signals(df, k, r, contraccion, ma_n, hold_max):
    close = df["close"]
    ind = indicators(df, k, r, contraccion, ma_n, hold_max)

    racha_ok = ind["streak_bajista"] >= k
    contraccion_ok = ind["ratio_rango"] < contraccion
    debajo_ma = close < ind["ma"]

    raw_entry = (racha_ok & contraccion_ok & debajo_ma).fillna(False)

    cruza_ma_arriba = (close > ind["ma"]).fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    raw_entry_arr = raw_entry.to_numpy()
    cruza_arr = cruza_ma_arriba.to_numpy()

    in_position = False
    bars_in_trade = 0

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            if cruza_arr[i] or bars_in_trade >= hold_max:
                exits[i] = True
                in_position = False
                bars_in_trade = 0
        else:
            if raw_entry_arr[i]:
                entries[i] = True
                in_position = True
                bars_in_trade = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits