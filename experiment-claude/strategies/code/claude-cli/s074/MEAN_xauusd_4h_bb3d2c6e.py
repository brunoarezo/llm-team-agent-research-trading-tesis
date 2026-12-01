import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_bajistas": (3, 10, "int"),
    "atr_n": (7, 30, "int"),
    "umbral_atr": (1.0, 4.0, "float"),
    "ventana_ma": (10, 60, "int"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, n_bajistas, atr_n, umbral_atr, ventana_ma, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    # True Range y ATR (Wilder simplificado con media móvil simple)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()

    # Conteo de cierres consecutivos por debajo del cierre previo
    caida = (close < prev_close).astype(int)
    racha_bajista = caida.rolling(window=n_bajistas, min_periods=n_bajistas).sum()

    # Desplazamiento acumulado desde hace n_bajistas barras
    caida_acumulada = close.shift(n_bajistas) - close

    # Desplazamiento normalizado por ATR
    desplazamiento_atr = caida_acumulada / atr

    # Media móvil de referencia para la salida
    media_movil = close.rolling(window=ventana_ma, min_periods=ventana_ma).mean()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["racha_bajista"] = racha_bajista
    out["caida_acumulada"] = caida_acumulada
    out["desplazamiento_atr"] = desplazamiento_atr
    out["media_movil"] = media_movil
    return out


def generate_signals(df, n_bajistas, atr_n, umbral_atr, ventana_ma, hold_max):
    close = df["close"]
    ind = indicators(df, n_bajistas, atr_n, umbral_atr, ventana_ma, hold_max)

    racha_bajista = ind["racha_bajista"]
    desplazamiento_atr = ind["desplazamiento_atr"]
    media_movil = ind["media_movil"]

    condicion_racha = racha_bajista >= n_bajistas
    condicion_impulso = desplazamiento_atr >= umbral_atr

    entries_raw = (condicion_racha & condicion_impulso).fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0

    entries_arr = entries_raw.to_numpy()
    close_arr = close.to_numpy()
    ma_arr = media_movil.to_numpy()

    entries_out = np.zeros(len(df), dtype=bool)
    exits_out = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if en_posicion:
            barras_en_posicion += 1
            recuperado = (not np.isnan(ma_arr[i])) and (close_arr[i] > ma_arr[i])
            tiempo_agotado = barras_en_posicion >= hold_max
            if recuperado or tiempo_agotado:
                exits_out[i] = True
                en_posicion = False
                barras_en_posicion = 0
        else:
            if entries_arr[i]:
                entries_out[i] = True
                en_posicion = True
                barras_en_posicion = 0

    entries = pd.Series(entries_out, index=df.index)
    exits = pd.Series(exits_out, index=df.index)

    return entries, exits