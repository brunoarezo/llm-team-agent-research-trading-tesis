import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_cierre": (11, 16, "int"),
    "barras_sesion": (3, 8, "int"),
    "umbral_pos": (0.15, 0.75, "float"),
    "hold_barras": (1, 3, "int"),
}


def indicators(df, hora_cierre, barras_sesion, umbral_pos, hold_barras):
    idx = df.index
    hour = idx.hour

    fecha = idx.normalize()
    fecha_ser = pd.Series(fecha, index=idx)

    es_ultima_barra = hour >= hora_cierre

    rango_min = df["low"].rolling(window=barras_sesion, min_periods=barras_sesion).min()
    rango_max = df["high"].rolling(window=barras_sesion, min_periods=barras_sesion).max()

    denom = (rango_max - rango_min)
    pos_en_rango = (df["close"] - rango_min) / denom.replace(0, np.nan)

    mismo_dia_que_inicio_ventana = (
        fecha_ser == fecha_ser.shift(barras_sesion - 1)
    )

    out = pd.DataFrame(index=idx)
    out["hour"] = hour
    out["es_ultima_barra"] = es_ultima_barra
    out["rango_min"] = rango_min
    out["rango_max"] = rango_max
    out["pos_en_rango"] = pos_en_rango
    out["mismo_dia_ventana"] = mismo_dia_que_inicio_ventana
    out["fecha"] = fecha_ser
    return out


def generate_signals(df, hora_cierre, barras_sesion, umbral_pos, hold_barras):
    ind = indicators(df, hora_cierre, barras_sesion, umbral_pos, hold_barras)

    condicion_entrada = (
        ind["es_ultima_barra"]
        & ind["mismo_dia_ventana"]
        & ind["pos_en_rango"].notna()
        & (ind["pos_en_rango"] < umbral_pos)
    )

    entries = condicion_entrada.fillna(False)

    exits = entries.shift(hold_barras).fillna(False).astype(bool)

    entries = entries.reindex(df.index, fill_value=False)
    exits = exits.reindex(df.index, fill_value=False)

    return entries, exits