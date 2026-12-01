import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_canal": (10, 60, "int"),
    "n_rango": (10, 40, "int"),
    "mult_rango": (0.8, 2.0, "float"),
    "n_trail": (5, 30, "int"),
    "hold_max": (10, 80, "int"),
}


def indicators(df, n_canal, n_rango, mult_rango, n_trail, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    max_canal_prev = high.shift(1).rolling(window=n_canal, min_periods=n_canal).max()
    rango = (high - low)
    rango_medio_prev = rango.shift(1).rolling(window=n_rango, min_periods=n_rango).mean()
    min_trail_prev = low.shift(1).rolling(window=n_trail, min_periods=n_trail).min()

    out = pd.DataFrame(index=df.index)
    out["max_canal_prev"] = max_canal_prev
    out["rango"] = rango
    out["rango_medio_prev"] = rango_medio_prev
    out["umbral_rango"] = rango_medio_prev * mult_rango
    out["min_trail_prev"] = min_trail_prev
    return out


def generate_signals(df, n_canal, n_rango, mult_rango, n_trail, hold_max):
    ind = indicators(df, n_canal, n_rango, mult_rango, n_trail, hold_max)
    close = df["close"]

    ruptura = close > ind["max_canal_prev"]
    expansion = ind["rango"] > ind["umbral_rango"]

    entries_raw = (ruptura & expansion).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0
    min_trail_vals = ind["min_trail_prev"].values
    entries_vals = entries_raw.values
    close_vals = close.values

    for i in range(n):
        if not en_posicion:
            if entries_vals[i]:
                entries.iloc[i] = True
                en_posicion = True
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            salida_trail = (not np.isnan(min_trail_vals[i])) and (close_vals[i] < min_trail_vals[i])
            salida_tiempo = barras_en_posicion >= hold_max
            if salida_trail or salida_tiempo:
                exits.iloc[i] = True
                en_posicion = False
                barras_en_posicion = 0

    return entries, exits