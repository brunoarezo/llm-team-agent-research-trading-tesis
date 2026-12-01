import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_larga": (30, 120, "int"),
    "n_corta": (5, 20, "int"),
    "n_pendiente": (5, 40, "int"),
    "prof_max": (0.02, 0.15, "float"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, n_larga, n_corta, n_pendiente, prof_max, hold_max):
    close = df["close"]

    ma_larga = close.rolling(window=n_larga, min_periods=n_larga).mean()
    ma_corta = close.rolling(window=n_corta, min_periods=n_corta).mean()

    # Valor de la media larga hace n_pendiente barras (solo pasado, shift positivo)
    ma_larga_prev = ma_larga.shift(n_pendiente)

    # Maximo de las ultimas n_larga barras (ventana trailing que incluye la barra actual)
    max_reciente = close.rolling(window=n_larga, min_periods=n_larga).max()

    # Profundidad relativa del retroceso desde ese maximo reciente
    retroceso = (max_reciente - close) / max_reciente

    pendiente_ok = ma_larga > ma_larga_prev
    tendencia_activa = (close > ma_larga) & pendiente_ok

    out = pd.DataFrame(index=df.index)
    out["ma_larga"] = ma_larga
    out["ma_corta"] = ma_corta
    out["ma_larga_prev"] = ma_larga_prev
    out["max_reciente"] = max_reciente
    out["retroceso"] = retroceso
    out["pendiente_ok"] = pendiente_ok
    out["tendencia_activa"] = tendencia_activa
    return out


def generate_signals(df, n_larga, n_corta, n_pendiente, prof_max, hold_max):
    ind = indicators(df, n_larga, n_corta, n_pendiente, prof_max, hold_max)
    close = df["close"]

    condicion_entrada = (
        ind["tendencia_activa"]
        & (close < ind["ma_corta"])
        & (close > ind["ma_larga"])
        & (ind["retroceso"] <= prof_max)
    ).fillna(False)

    salida_corta_cond = (close > ind["ma_corta"]).fillna(False)
    fallo_tendencia_cond = (close < ind["ma_larga"]).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    cond_entrada_vals = condicion_entrada.to_numpy()
    salida_corta_vals = salida_corta_cond.to_numpy()
    fallo_tendencia_vals = fallo_tendencia_cond.to_numpy()

    entries_vals = np.zeros(n, dtype=bool)
    exits_vals = np.zeros(n, dtype=bool)

    en_posicion = False
    barras_en_posicion = 0

    for i in range(n):
        if not en_posicion:
            if cond_entrada_vals[i]:
                entries_vals[i] = True
                en_posicion = True
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            tiempo_agotado = barras_en_posicion >= hold_max
            if salida_corta_vals[i] or fallo_tendencia_vals[i] or tiempo_agotado:
                exits_vals[i] = True
                en_posicion = False

    entries[:] = entries_vals
    exits[:] = exits_vals

    return entries, exits