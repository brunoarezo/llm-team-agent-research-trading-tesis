import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vent_tendencia": (40, 220, "int"),
    "vent_corta": (5, 30, "int"),
    "k_desv": (0.5, 3.0, "float"),
    "hold_max": (4, 20, "int"),
}


def indicators(df, vent_tendencia, vent_corta, k_desv, hold_max):
    close = df["close"]

    sma_larga = close.rolling(vent_tendencia).mean()
    mitad = max(int(vent_tendencia // 2), 1)
    sma_larga_prev = sma_larga.shift(mitad)
    tendencia_alcista = (close > sma_larga) & (sma_larga > sma_larga_prev)

    sma_corta = close.rolling(vent_corta).mean()
    retornos_cortos = close.pct_change()
    std_corta = retornos_cortos.rolling(vent_corta).std() * close
    banda_inferior = sma_corta - k_desv * std_corta

    out = pd.DataFrame(index=df.index)
    out["sma_larga"] = sma_larga
    out["sma_larga_prev"] = sma_larga_prev
    out["tendencia_alcista"] = tendencia_alcista.astype(float)
    out["sma_corta"] = sma_corta
    out["std_corta"] = std_corta
    out["banda_inferior"] = banda_inferior
    out["dist_banda"] = close - banda_inferior
    return out


def generate_signals(df, vent_tendencia, vent_corta, k_desv, hold_max):
    close = df["close"]
    ind = indicators(df, vent_tendencia, vent_corta, k_desv, hold_max)

    tendencia_alcista = ind["tendencia_alcista"] > 0.5
    retroceso = close < ind["banda_inferior"]

    entradas_raw = tendencia_alcista & retroceso
    entradas_raw = entradas_raw.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0

    sma_corta = ind["sma_corta"]
    sma_larga = ind["sma_larga"]

    close_vals = close.values
    sma_corta_vals = sma_corta.values
    sma_larga_vals = sma_larga.values
    entradas_raw_vals = entradas_raw.values

    entries_vals = np.zeros(n, dtype=bool)
    exits_vals = np.zeros(n, dtype=bool)

    for i in range(n):
        if not en_posicion:
            if entradas_raw_vals[i]:
                en_posicion = True
                barras_en_posicion = 0
                entries_vals[i] = True
        else:
            barras_en_posicion += 1
            recupero_media = (not np.isnan(close_vals[i])) and (not np.isnan(sma_corta_vals[i])) and (close_vals[i] >= sma_corta_vals[i])
            perdio_tendencia = (not np.isnan(close_vals[i])) and (not np.isnan(sma_larga_vals[i])) and (close_vals[i] < sma_larga_vals[i])
            tiempo_agotado = barras_en_posicion >= hold_max

            if recupero_media or perdio_tendencia or tiempo_agotado:
                exits_vals[i] = True
                en_posicion = False
                barras_en_posicion = 0

    entries = pd.Series(entries_vals, index=df.index)
    exits = pd.Series(exits_vals, index=df.index)

    return entries, exits