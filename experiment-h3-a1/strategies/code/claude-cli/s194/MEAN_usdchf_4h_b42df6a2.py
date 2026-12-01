import pandas as pd
import numpy as np

PARAM_SPACE = {
    "rango_n": (10, 60, "int"),
    "q_low": (0.05, 0.30, "float"),
    "hold_max": (3, 20, "int"),
}


def indicators(df, rango_n, q_low, hold_max):
    high_n = df["high"].rolling(rango_n).max()
    low_n = df["low"].rolling(rango_n).min()
    rango = (high_n - low_n).replace(0, np.nan)

    posicion_en_rango = (df["close"] - low_n) / rango

    umbral_rango = low_n + q_low * (high_n - low_n)

    mediana_vol = df["volume"].rolling(rango_n).median()

    sma_close = df["close"].rolling(rango_n).mean()

    out = pd.DataFrame(index=df.index)
    out["high_n"] = high_n
    out["low_n"] = low_n
    out["posicion_en_rango"] = posicion_en_rango
    out["umbral_rango"] = umbral_rango
    out["mediana_vol"] = mediana_vol
    out["sma_close"] = sma_close
    return out


def generate_signals(df, rango_n, q_low, hold_max):
    ind = indicators(df, rango_n, q_low, hold_max)

    cierre_en_cola_baja = df["close"] <= ind["umbral_rango"]
    tics_bajos = df["volume"] < ind["mediana_vol"]

    datos_validos = ind["high_n"].notna() & ind["low_n"].notna() & ind["mediana_vol"].notna()

    entries = cierre_en_cola_baja & tics_bajos & datos_validos
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    close_vals = df["close"].values
    sma_vals = ind["sma_close"].values
    entries_vals = entries.values

    en_posicion = False
    barras_en_posicion = 0

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            sma_valida = not np.isnan(sma_vals[i])
            salir_por_sma = sma_valida and close_vals[i] > sma_vals[i]
            salir_por_tiempo = barras_en_posicion >= hold_max
            if salir_por_sma or salir_por_tiempo:
                exits.iloc[i] = True
                en_posicion = False
                barras_en_posicion = 0
        elif entries_vals[i]:
            en_posicion = True
            barras_en_posicion = 0

    return entries, exits