import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_bajadas": (2, 4, "int"),
    "min_caida_atr": (0.5, 2.0, "float"),
    "atr_len": (20, 60, "int"),
    "hold_max": (2, 8, "int"),
}


def indicators(df, n_bajadas, min_caida_atr, atr_len, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_len, min_periods=atr_len).mean()

    es_bajada = close < prev_close

    # Conteo de cierres consecutivos a la baja (racha actual)
    racha_bajadas = pd.Series(0, index=df.index, dtype=float)
    contador = 0
    valores = []
    for flag in es_bajada.fillna(False):
        if flag:
            contador += 1
        else:
            contador = 0
        valores.append(contador)
    racha_bajadas = pd.Series(valores, index=df.index)

    # Caída acumulada desde el cierre previo al inicio de la racha hasta el cierre actual
    close_inicio_racha = close.shift(n_bajadas)
    caida_acumulada = close_inicio_racha - close
    caida_en_atr = caida_acumulada / atr

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["racha_bajadas"] = racha_bajadas
    out["caida_acumulada"] = caida_acumulada
    out["caida_en_atr"] = caida_en_atr
    return out


def generate_signals(df, n_bajadas, min_caida_atr, atr_len, hold_max):
    close = df["close"]
    high = df["high"]
    prev_high = high.shift(1)

    ind = indicators(df, n_bajadas, min_caida_atr, atr_len, hold_max)
    racha_bajadas = ind["racha_bajadas"]
    caida_en_atr = ind["caida_en_atr"]

    condicion_entrada = (racha_bajadas >= n_bajadas) & (caida_en_atr >= min_caida_atr)
    condicion_entrada = condicion_entrada.fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0

    idx = df.index
    n = len(idx)
    close_vals = close.values
    high_vals = high.values
    prev_high_vals = prev_high.values
    entrada_vals = condicion_entrada.values

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            salida_fuerte = (not np.isnan(close_vals[i])) and (not np.isnan(prev_high_vals[i])) and (close_vals[i] > prev_high_vals[i])
            salida_tiempo = barras_en_posicion >= hold_max
            if salida_fuerte or salida_tiempo:
                exits_arr[i] = True
                en_posicion = False
                barras_en_posicion = 0
        else:
            if entrada_vals[i]:
                entries_arr[i] = True
                en_posicion = True
                barras_en_posicion = 0

    entries = pd.Series(entries_arr, index=idx)
    exits = pd.Series(exits_arr, index=idx)

    return entries, exits