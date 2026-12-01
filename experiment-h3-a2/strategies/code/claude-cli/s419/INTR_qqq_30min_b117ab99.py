import pandas as pd
import numpy as np

PARAM_SPACE = {
    "exp_umbral": (1.0, 3.0, "float"),
    "rango_lookback": (10, 80, "int"),
    "hold_bars": (1, 5, "int"),
    "cierre_pos_entrada": (0.6, 0.9, "float"),
    "cierre_pos_salida": (0.1, 0.4, "float"),
}


def indicators(df, exp_umbral, rango_lookback, hold_bars, cierre_pos_entrada, cierre_pos_salida):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    rango = (high - low)
    rango_rel_base = rango / close
    rango_media = rango_rel_base.rolling(rango_lookback, min_periods=rango_lookback).mean()
    rango_rel = rango_rel_base / rango_media

    rango_efectivo = (high - low).replace(0, np.nan)
    cierre_pos = (close - low) / rango_efectivo
    cierre_pos = cierre_pos.fillna(0.5)

    volumen_creciente = volume > volume.shift(1)

    out = pd.DataFrame(index=df.index)
    out["rango_rel"] = rango_rel
    out["cierre_pos"] = cierre_pos
    out["volumen_creciente"] = volumen_creciente.astype(float)
    return out


def generate_signals(df, exp_umbral, rango_lookback, hold_bars, cierre_pos_entrada, cierre_pos_salida):
    ind = indicators(df, exp_umbral, rango_lookback, hold_bars, cierre_pos_entrada, cierre_pos_salida)

    rango_rel = ind["rango_rel"]
    cierre_pos = ind["cierre_pos"]
    volumen_creciente = ind["volumen_creciente"].astype(bool)

    fecha = df.index.normalize() if hasattr(df.index, "normalize") else pd.Series(df.index).dt.normalize()
    fecha_ser = pd.Series(fecha, index=df.index)
    es_ultima_barra_sesion = fecha_ser != fecha_ser.shift(-1)
    es_ultima_barra_sesion = es_ultima_barra_sesion.fillna(True)

    condicion_entrada = (
        (rango_rel > exp_umbral)
        & (cierre_pos > cierre_pos_entrada)
        & volumen_creciente
        & (~es_ultima_barra_sesion)
    )

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0
    fecha_entrada = None

    cond_arr = condicion_entrada.values
    cierre_pos_arr = cierre_pos.values
    fecha_arr = fecha_ser.values
    ultima_barra_arr = es_ultima_barra_sesion.values

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            agotado = cierre_pos_arr[i] < cierre_pos_salida
            fin_sesion = ultima_barra_arr[i]
            tiempo_cumplido = barras_en_posicion >= hold_bars
            if agotado or fin_sesion or tiempo_cumplido:
                exits_arr[i] = True
                en_posicion = False
                barras_en_posicion = 0
        else:
            if cond_arr[i]:
                entries_arr[i] = True
                en_posicion = True
                barras_en_posicion = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits