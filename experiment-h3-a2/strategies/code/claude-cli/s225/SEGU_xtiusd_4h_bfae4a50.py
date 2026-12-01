import pandas as pd
import numpy as np

PARAM_SPACE = {
    "rango_n": (10, 60, "int"),
    "pos_min": (0.55, 0.9, "float"),
    "hold_max": (3, 30, "int"),
}


def indicators(df, rango_n, pos_min, hold_max):
    high_max = df["high"].rolling(window=rango_n, min_periods=rango_n).max()
    low_min = df["low"].rolling(window=rango_n, min_periods=rango_n).min()
    rango = high_max - low_min
    rango_safe = rango.replace(0.0, np.nan)

    pos = (df["close"] - low_min) / rango_safe
    pos = pos.clip(lower=0.0, upper=1.0)

    barra_alcista = df["close"] > df["open"]

    out = pd.DataFrame(index=df.index)
    out["high_max"] = high_max
    out["low_min"] = low_min
    out["rango"] = rango
    out["pos"] = pos
    out["barra_alcista"] = barra_alcista.astype(float)
    return out


def generate_signals(df, rango_n, pos_min, hold_max):
    ind = indicators(df, rango_n, pos_min, hold_max)
    pos = ind["pos"]

    umbral_salida = 1.0 - pos_min

    cond_entrada = (pos > pos_min) & (df["close"] > df["open"])
    cond_salida_pos = pos < umbral_salida

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0

    pos_valores = pos.to_numpy()
    entrada_valores = cond_entrada.to_numpy()
    salida_pos_valores = cond_salida_pos.to_numpy()
    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if np.isnan(pos_valores[i]):
            continue

        if not en_posicion:
            if entrada_valores[i]:
                entries_arr[i] = True
                en_posicion = True
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            if salida_pos_valores[i] or barras_en_posicion >= hold_max:
                exits_arr[i] = True
                en_posicion = False
                barras_en_posicion = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits