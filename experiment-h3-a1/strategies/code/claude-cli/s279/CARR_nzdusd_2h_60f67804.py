import pandas as pd
import numpy as np

PARAM_SPACE = {
    "act_lookback": (10, 60, "int"),
    "act_umbral": (0.4, 0.9, "float"),
    "trend_n": (10, 60, "int"),
    "hold_bars": (3, 20, "int"),
    "expansion_umbral": (0.3, 1.5, "float"),
}


def indicators(df, act_lookback, act_umbral, trend_n, hold_bars, expansion_umbral):
    close = df["close"]
    volume = df["volume"]

    vol_media = volume.rolling(act_lookback).mean()
    actividad = volume / vol_media

    media_trend = close.rolling(trend_n).mean()
    cierre_sobre_media = close - media_trend

    out = pd.DataFrame(index=df.index)
    out["actividad"] = actividad
    out["media_trend"] = media_trend
    out["cierre_sobre_media"] = cierre_sobre_media
    out["baja_actividad"] = actividad < act_umbral
    out["deriva_alcista"] = close > media_trend
    return out


def generate_signals(df, act_lookback, act_umbral, trend_n, hold_bars, expansion_umbral):
    ind = indicators(df, act_lookback, act_umbral, trend_n, hold_bars, expansion_umbral)

    condicion_entrada = ind["baja_actividad"] & ind["deriva_alcista"]

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    n = len(df)
    actividad = ind["actividad"]
    umbral_expansion = 1.0 + expansion_umbral

    en_posicion = False
    barras_en_posicion = 0

    cond_arr = condicion_entrada.to_numpy()
    act_arr = actividad.to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not en_posicion:
            if cond_arr[i]:
                entries_arr[i] = True
                en_posicion = True
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            actividad_volvio = (not np.isnan(act_arr[i])) and act_arr[i] > umbral_expansion
            if barras_en_posicion >= hold_bars or actividad_volvio:
                exits_arr[i] = True
                en_posicion = False
                barras_en_posicion = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits