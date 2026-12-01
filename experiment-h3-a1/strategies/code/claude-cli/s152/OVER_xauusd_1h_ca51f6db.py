import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_entrada": (18, 23, "int"),
    "hora_salida": (2, 8, "int"),
    "atr_n": (5, 30, "int"),
    "mult_atr": (1.0, 3.0, "float"),
    "max_barras": (4, 20, "int"),
}


def indicators(df, hora_entrada, hora_salida, atr_n, mult_atr, max_barras):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    atr = true_range.rolling(window=atr_n, min_periods=atr_n).mean()
    atr_mediana = atr.rolling(window=100, min_periods=100).median()

    hour = pd.Series(df.index.hour, index=df.index)

    out = pd.DataFrame(
        {
            "true_range": true_range,
            "atr": atr,
            "atr_mediana": atr_mediana,
            "ratio_atr": atr / atr_mediana,
            "hour": hour,
        },
        index=df.index,
    )
    return out


def generate_signals(df, hora_entrada, hora_salida, atr_n, mult_atr, max_barras):
    ind = indicators(df, hora_entrada, hora_salida, atr_n, mult_atr, max_barras)

    hour = ind["hour"].values
    filtro_calma = (ind["atr"] <= mult_atr * ind["atr_mediana"]).values
    atr_valido = ind["atr_mediana"].notna().values

    cond_entrada = (hour == hora_entrada) & filtro_calma & atr_valido
    cond_salida_hora = hour == hora_salida

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    en_posicion = False
    barras_en_posicion = 0

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            if cond_salida_hora[i] or barras_en_posicion >= max_barras:
                exits[i] = True
                en_posicion = False
                barras_en_posicion = 0
        else:
            if cond_entrada[i]:
                entries[i] = True
                en_posicion = True
                barras_en_posicion = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits