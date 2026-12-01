import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "N": (60, 120, "int"),
    "k": (1.5, 3.0, "float"),
    "m": (0.5, 2.0, "float"),
    "h": (4, 8, "int"),
}


def indicators(df, N, k, m, h):
    close = df["close"]
    media = close.rolling(window=N, min_periods=N).mean()
    desvio = close.rolling(window=N, min_periods=N).std(ddof=0)

    nivel_perforacion = media - k * desvio
    nivel_abandono = media - 2 * k * desvio

    out = pd.DataFrame(index=df.index)
    out["media"] = media
    out["desvio"] = desvio
    out["nivel_perforacion"] = nivel_perforacion
    out["nivel_abandono"] = nivel_abandono
    return out


def generate_signals(df, N, k, m, h):
    close = df["close"]
    low = df["low"]

    ind = indicators(df, N, k, m, h)
    nivel_perforacion = ind["nivel_perforacion"]
    desvio = ind["desvio"]
    media = ind["media"]

    hour = df.index.hour
    hora_valida = hour != 0

    perfora = low < nivel_perforacion
    recupera = close > nivel_perforacion
    valido = nivel_perforacion.notna() & desvio.notna()

    entry_signal = hora_valida & perfora & recupera & valido

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0
    nivel_memorizado = np.nan
    desvio_memorizado = np.nan

    close_vals = close.values
    media_vals = media.values
    desvio_vals = desvio.values
    entry_signal_vals = entry_signal.values
    nivel_perforacion_vals = nivel_perforacion.values

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            objetivo = nivel_memorizado + m * desvio_memorizado
            media_i = media_vals[i]
            desvio_i = desvio_vals[i]
            abandono_valido = not math.isnan(media_i) and not math.isnan(desvio_i)
            abandono_nivel = media_i - 2.0 * k * desvio_i if abandono_valido else np.nan

            cond_objetivo = close_vals[i] >= objetivo
            cond_abandono = abandono_valido and (close_vals[i] < abandono_nivel)
            cond_tiempo = barras_en_posicion >= h

            if cond_objetivo or cond_abandono or cond_tiempo:
                exits.iloc[i] = True
                en_posicion = False
                barras_en_posicion = 0
                nivel_memorizado = np.nan
                desvio_memorizado = np.nan
        else:
            if entry_signal_vals[i]:
                entries.iloc[i] = True
                en_posicion = True
                barras_en_posicion = 0
                nivel_memorizado = nivel_perforacion_vals[i]
                desvio_memorizado = desvio_vals[i]

    return entries, exits