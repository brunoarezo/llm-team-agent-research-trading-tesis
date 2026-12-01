import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_larga": (100, 300, "int"),
    "ma_corta": (10, 40, "int"),
    "lookback_min": (3, 20, "int"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, ma_larga, ma_corta, lookback_min, hold_max):
    sma_larga = df["close"].rolling(ma_larga).mean()
    sma_corta = df["close"].rolling(ma_corta).mean()
    min_lookback = df["close"].rolling(lookback_min).min()

    estructura_alcista = df["close"] > sma_larga
    debilidad = df["close"] < sma_corta
    retroceso_somero = df["close"] > min_lookback
    vela_alcista = df["close"] > df["open"]

    out = pd.DataFrame(index=df.index)
    out["sma_larga"] = sma_larga
    out["sma_corta"] = sma_corta
    out["min_lookback"] = min_lookback
    out["estructura_alcista"] = estructura_alcista
    out["debilidad"] = debilidad
    out["retroceso_somero"] = retroceso_somero
    out["vela_alcista"] = vela_alcista
    return out


def generate_signals(df, ma_larga, ma_corta, lookback_min, hold_max):
    ind = indicators(df, ma_larga, ma_corta, lookback_min, hold_max)

    entries = (
        ind["estructura_alcista"]
        & ind["debilidad"]
        & ind["retroceso_somero"]
        & ind["vela_alcista"]
    ).fillna(False)

    cierre_sobre_corta = (df["close"] > ind["sma_corta"]).fillna(False)

    entries_arr = entries.to_numpy()
    salida_media_arr = cierre_sobre_corta.to_numpy()
    n = len(df)

    exits_arr = np.zeros(n, dtype=bool)
    en_posicion = False
    barras_en_posicion = 0

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            if salida_media_arr[i] or barras_en_posicion >= hold_max:
                exits_arr[i] = True
                en_posicion = False
                barras_en_posicion = 0
                continue

        if not en_posicion and entries_arr[i]:
            en_posicion = True
            barras_en_posicion = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits