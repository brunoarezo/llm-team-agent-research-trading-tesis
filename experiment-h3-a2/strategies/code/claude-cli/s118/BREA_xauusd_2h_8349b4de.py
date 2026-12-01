import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_breakout": (10, 50, "int"),
    "compresion_pct": (20.0, 60.0, "float"),
    "salida_n": (5, 30, "int"),
    "hold_max": (10, 80, "int"),
}


def indicators(df, n_breakout, compresion_pct, salida_n, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_high_n = high.shift(1).rolling(window=n_breakout, min_periods=n_breakout).max()
    prev_low_salida = low.shift(1).rolling(window=salida_n, min_periods=salida_n).min()

    rango = (high - low)
    rango_medio_n = rango.rolling(window=n_breakout, min_periods=n_breakout).mean()
    rango_medio_200 = rango.rolling(window=200, min_periods=200).mean()

    umbral_compresion = rango_medio_200.rolling(window=200, min_periods=200).quantile(
        compresion_pct / 100.0
    )

    comprimido = rango_medio_n < umbral_compresion

    out = pd.DataFrame(index=df.index)
    out["prev_high_n"] = prev_high_n
    out["prev_low_salida"] = prev_low_salida
    out["rango_medio_n"] = rango_medio_n
    out["rango_medio_200"] = rango_medio_200
    out["umbral_compresion"] = umbral_compresion
    out["comprimido"] = comprimido.astype(float)
    out["close"] = close
    return out


def generate_signals(df, n_breakout, compresion_pct, salida_n, hold_max):
    ind = indicators(df, n_breakout, compresion_pct, salida_n, hold_max)

    close = df["close"]

    breakout = close > ind["prev_high_n"]
    comprimido = ind["comprimido"] > 0.5

    entries = (breakout & comprimido).fillna(False)

    exit_by_low = close < ind["prev_low_salida"]
    exit_by_low = exit_by_low.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_position = 0

    entries_arr = entries.to_numpy()
    exit_low_arr = exit_by_low.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_in_position += 1
            if exit_low_arr[i] or bars_in_position >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_in_position = 0
        else:
            if entries_arr[i]:
                in_position = True
                bars_in_position = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits