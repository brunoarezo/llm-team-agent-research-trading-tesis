import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_larga": (50, 250, "int"),
    "ventana_atr": (5, 30, "int"),
    "retro_atr": (0.5, 3.0, "float"),
    "ventana_max": (5, 40, "int"),
    "hold_max": (10, 80, "int"),
}


def indicators(df, ventana_larga, ventana_atr, retro_atr, ventana_max, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ma_larga = close.rolling(ventana_larga, min_periods=ventana_larga).mean()

    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(ventana_atr, min_periods=ventana_atr).mean()

    max_prev = high.shift(1).rolling(ventana_max, min_periods=ventana_max).max()

    retroceso = max_prev - close
    retroceso_en_atr = retroceso / atr.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["ma_larga"] = ma_larga
    out["atr"] = atr
    out["max_prev"] = max_prev
    out["retroceso_en_atr"] = retroceso_en_atr
    out["tendencia_intacta"] = close > ma_larga
    return out


def generate_signals(df, ventana_larga, ventana_atr, retro_atr, ventana_max, hold_max):
    close = df["close"]
    ind = indicators(df, ventana_larga, ventana_atr, retro_atr, ventana_max, hold_max)

    tendencia_intacta = ind["tendencia_intacta"]
    retroceso_suficiente = ind["retroceso_en_atr"] >= retro_atr
    reanudacion = close > close.shift(1)

    entries = (tendencia_intacta & retroceso_suficiente & reanudacion).fillna(False)

    recupera_max = close >= ind["max_prev"]
    cruza_baja_ma = close < ind["ma_larga"]

    valid = entries.copy()
    exits = pd.Series(False, index=df.index)

    barras_en_posicion = 0
    en_posicion = False

    entries_arr = entries.to_numpy()
    recupera_arr = recupera_max.to_numpy()
    cruza_arr = cruza_baja_ma.to_numpy()
    exits_arr = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if en_posicion:
            barras_en_posicion += 1
            salir = recupera_arr[i] or cruza_arr[i] or (barras_en_posicion >= hold_max)
            if salir:
                exits_arr[i] = True
                en_posicion = False
                barras_en_posicion = 0
        if not en_posicion and entries_arr[i]:
            en_posicion = True
            barras_en_posicion = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits