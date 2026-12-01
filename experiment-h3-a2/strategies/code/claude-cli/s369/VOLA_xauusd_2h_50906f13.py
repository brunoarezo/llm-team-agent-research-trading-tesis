import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_corta": (3, 12, "int"),
    "ventana_larga": (15, 60, "int"),
    "pico_mult": (1.2, 2.5, "float"),
    "contrac": (0.3, 0.9, "float"),
    "hold_max": (3, 20, "int"),
}


def _atr(df, window):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(window, min_periods=window).mean()


def indicators(df, ventana_corta, ventana_larga, pico_mult, contrac, hold_max):
    atr_corta = _atr(df, ventana_corta)
    atr_larga = _atr(df, ventana_larga)

    rango = df["high"] - df["low"]
    rango_prev = rango.shift(1)

    lookback = ventana_larga

    ratio_atr = atr_corta / atr_larga

    # Pico relativo reciente: el ratio atr_corta/atr_larga alcanzó un máximo
    # sobre pico_mult en las últimas `lookback` barras (sin mirar el futuro:
    # usamos rolling max hasta la barra previa).
    ratio_atr_prev = ratio_atr.shift(1)
    pico_reciente_max = ratio_atr_prev.rolling(lookback, min_periods=lookback).max()

    rango_max_lookback = rango_prev.rolling(lookback, min_periods=lookback).max()
    contraccion = rango_prev / rango_max_lookback

    volumen_prev = df["volume"].shift(1)
    vol_mediana = df["volume"].rolling(ventana_larga, min_periods=ventana_larga).median()
    vol_mediana_prev = vol_mediana.shift(1)

    close_prev = df["close"].shift(1)
    min_lookback = df["low"].rolling(lookback, min_periods=lookback).min()
    min_lookback_prev = min_lookback.shift(1)

    out = pd.DataFrame(index=df.index)
    out["atr_corta"] = atr_corta
    out["atr_larga"] = atr_larga
    out["ratio_atr"] = ratio_atr
    out["pico_reciente_max"] = pico_reciente_max
    out["rango_prev"] = rango_prev
    out["rango_max_lookback"] = rango_max_lookback
    out["contraccion"] = contraccion
    out["volumen_prev"] = volumen_prev
    out["vol_mediana_prev"] = vol_mediana_prev
    out["close_prev"] = close_prev
    out["min_lookback_prev"] = min_lookback_prev
    return out


def generate_signals(df, ventana_corta, ventana_larga, pico_mult, contrac, hold_max):
    ind = indicators(df, ventana_corta, ventana_larga, pico_mult, contrac, hold_max)

    pico_agotado = ind["pico_reciente_max"] > pico_mult
    contraccion_ok = ind["contraccion"] < contrac
    volumen_bajo = ind["volumen_prev"] < ind["vol_mediana_prev"]
    cierre_sobre_minimo = ind["close_prev"] > ind["min_lookback_prev"]

    entries = pico_agotado & contraccion_ok & volumen_bajo & cierre_sobre_minimo
    entries = entries.fillna(False)

    salida_vol = ind["atr_corta"] < ind["atr_larga"]
    salida_vol = salida_vol.fillna(False)

    exits = salida_vol.copy()

    # Salida por tiempo máximo de hold: contamos barras desde cada entrada
    # usando solo información pasada (sin lookahead), de forma vectorizada
    # con un bucle sobre el estado de posición.
    in_position = False
    bars_in_pos = 0
    exit_time = np.zeros(len(df), dtype=bool)
    entries_arr = entries.to_numpy()
    exits_vol_arr = salida_vol.to_numpy()

    for i in range(len(df)):
        if in_position:
            bars_in_pos += 1
            if bars_in_pos >= hold_max:
                exit_time[i] = True
                in_position = False
                bars_in_pos = 0
            elif exits_vol_arr[i]:
                in_position = False
                bars_in_pos = 0
        if not in_position and entries_arr[i]:
            in_position = True
            bars_in_pos = 0

    exit_time_series = pd.Series(exit_time, index=df.index)
    exits = (salida_vol | exit_time_series).fillna(False)

    return entries, exits