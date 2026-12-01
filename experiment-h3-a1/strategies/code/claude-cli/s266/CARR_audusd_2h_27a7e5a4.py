import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ancla_larga": (100, 400, "int"),
    "n_retroceso": (5, 30, "int"),
    "k_seq": (2, 6, "int"),
    "hold_max": (10, 60, "int"),
}


def indicators(df, ancla_larga, n_retroceso, k_seq, hold_max):
    close = df["close"]

    media_larga = close.rolling(ancla_larga).mean()
    media_retroceso = close.rolling(n_retroceso).mean()
    min_retroceso = close.rolling(n_retroceso).min()

    bajada = close < close.shift(1)
    # racha de cierres consecutivos a la baja (incluyendo la barra actual)
    grupo = (~bajada).cumsum()
    racha_bajista = bajada.groupby(grupo).cumsum()

    out = pd.DataFrame(index=df.index)
    out["media_larga"] = media_larga
    out["media_retroceso"] = media_retroceso
    out["min_retroceso"] = min_retroceso
    out["racha_bajista"] = racha_bajista
    out["tendencia_activa"] = (close > media_larga).astype(int)
    out["retroceso_detectado"] = (
        (close < min_retroceso) | (close < media_retroceso)
    ).astype(int)
    return out


def generate_signals(df, ancla_larga, n_retroceso, k_seq, hold_max):
    close = df["close"]
    ind = indicators(df, ancla_larga, n_retroceso, k_seq, hold_max)

    tendencia_activa = close > ind["media_larga"]
    retroceso = (close < ind["min_retroceso"]) | (close < ind["media_retroceso"])
    racha_ok = ind["racha_bajista"] >= k_seq

    entries = (tendencia_activa & retroceso & racha_ok).fillna(False)

    salida_recuperacion = (close > ind["media_retroceso"]).fillna(False)

    exits = pd.Series(False, index=df.index)
    en_posicion = False
    barras_en_posicion = 0

    entries_arr = entries.to_numpy()
    salida_arr = salida_recuperacion.to_numpy()
    exits_arr = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if en_posicion:
            barras_en_posicion += 1
            if salida_arr[i] or barras_en_posicion >= hold_max:
                exits_arr[i] = True
                en_posicion = False
                barras_en_posicion = 0
        elif entries_arr[i]:
            en_posicion = True
            barras_en_posicion = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits