import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (20, 100, "int"),
    "salida_n": (5, 50, "int"),
    "max_hold": (10, 200, "int"),
}


def indicators(df, donchian_n, salida_n, max_hold):
    close = df["close"]

    canal_alto = close.shift(1).rolling(window=donchian_n, min_periods=donchian_n).max()
    canal_bajo = close.shift(1).rolling(window=salida_n, min_periods=salida_n).min()

    out = pd.DataFrame(index=df.index)
    out["canal_alto_entrada"] = canal_alto
    out["canal_bajo_salida"] = canal_bajo
    out["close"] = close
    return out


def generate_signals(df, donchian_n, salida_n, max_hold):
    ind = indicators(df, donchian_n, salida_n, max_hold)
    close = ind["close"]
    canal_alto = ind["canal_alto_entrada"]
    canal_bajo = ind["canal_bajo_salida"]

    entries_raw = close > canal_alto
    salida_canal = close < canal_bajo

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0

    close_vals = close.values
    canal_alto_valid = canal_alto.notna().values
    canal_bajo_valid = canal_bajo.notna().values
    entries_raw_vals = entries_raw.values
    salida_canal_vals = salida_canal.values

    for i in range(len(df)):
        if not en_posicion:
            if canal_alto_valid[i] and entries_raw_vals[i]:
                entries.iloc[i] = True
                en_posicion = True
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            salir_por_canal = canal_bajo_valid[i] and salida_canal_vals[i]
            salir_por_tiempo = barras_en_posicion >= max_hold
            if salir_por_canal or salir_por_tiempo:
                exits.iloc[i] = True
                en_posicion = False
                barras_en_posicion = 0

    return entries, exits