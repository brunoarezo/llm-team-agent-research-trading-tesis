import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "dia_entrada": (0, 3, "int"),
    "hold_barras": (2, 12, "int"),
    "atr_periodo": (5, 30, "int"),
    "stop_atr": (0.5, 4.0, "float"),
}

def _atr(df, atr_periodo):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(atr_periodo, min_periods=atr_periodo).mean()

def indicators(df, dia_entrada, hold_barras, atr_periodo, stop_atr):
    atr = _atr(df, atr_periodo)
    dow = df.index.dayofweek
    dow_ser = pd.Series(dow, index=df.index)
    es_dia_entrada = (dow_ser == dia_entrada)
    cambio_dia = dow_ser != dow_ser.shift(1)
    primera_barra_dia = es_dia_entrada & (cambio_dia | dow_ser.shift(1).isna())

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["dow"] = dow_ser
    out["primera_barra_dia_entrada"] = primera_barra_dia.astype(int)
    out["stop_nivel"] = df["close"] - stop_atr * atr
    return out

def generate_signals(df, dia_entrada, hold_barras, atr_periodo, stop_atr):
    ind = indicators(df, dia_entrada, hold_barras, atr_periodo, stop_atr)
    primera_barra_dia = ind["primera_barra_dia_entrada"].astype(bool)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entrada_precio = np.nan
    stop_precio = np.nan
    barras_en_pos = 0
    en_posicion = False

    close = df["close"].values
    atr_vals = ind["atr"].values
    entrada_flags = primera_barra_dia.values

    for i in range(n):
        if not en_posicion:
            if entrada_flags[i] and not math.isnan(atr_vals[i]):
                entries.iloc[i] = True
                en_posicion = True
                entrada_precio = close[i]
                stop_precio = entrada_precio - stop_atr * atr_vals[i]
                barras_en_pos = 0
        else:
            barras_en_pos += 1
            salir_por_stop = close[i] < stop_precio
            salir_por_tiempo = barras_en_pos >= hold_barras
            if salir_por_stop or salir_por_tiempo:
                exits.iloc[i] = True
                en_posicion = False
                entrada_precio = np.nan
                stop_precio = np.nan
                barras_en_pos = 0

    return entries, exits