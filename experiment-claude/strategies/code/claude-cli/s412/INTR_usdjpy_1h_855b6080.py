import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_ini": (4, 12, "int"),
    "ancho": (1, 6, "int"),
    "pos_rel": (0.1, 0.5, "float"),
    "hold_bars": (2, 12, "int"),
}


def indicators(df, hora_ini, ancho, pos_rel, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    fecha = df.index.normalize()
    fecha_ser = pd.Series(fecha, index=df.index)

    dia_high = high.groupby(fecha_ser).max()
    dia_low = low.groupby(fecha_ser).min()
    dia_open = df["open"].groupby(fecha_ser).first()
    dia_close = close.groupby(fecha_ser).last()

    rango_dia = (dia_high - dia_low)
    ret_dia = (dia_close - dia_open)
    mid_dia = (dia_high + dia_low) / 2.0

    # Desplazar un día: solo información del día natural previo ya cerrado
    rango_prev = rango_dia.shift(1)
    ret_prev = ret_dia.shift(1)
    mid_prev = mid_dia.shift(1)
    low_prev = dia_low.shift(1)
    high_prev = dia_high.shift(1)

    # Mapear a cada barra según su fecha (día natural actual)
    rango_prev_barra = fecha_ser.map(rango_prev)
    ret_prev_barra = fecha_ser.map(ret_prev)
    mid_prev_barra = fecha_ser.map(mid_prev)
    low_prev_barra = fecha_ser.map(low_prev)
    high_prev_barra = fecha_ser.map(high_prev)

    # Posicion relativa del cierre de la barra ANTERIOR (ya cerrada) dentro
    # del rango del dia natural previo completo
    close_prev_barra = close.shift(1)
    rango_valido = rango_prev_barra.replace(0, np.nan)
    pos_en_rango = (close_prev_barra - low_prev_barra) / rango_valido

    hora = df.index.hour
    ventana = ((hora >= hora_ini) & (hora < hora_ini + ancho)).astype(int)

    out = pd.DataFrame(index=df.index)
    out["rango_prev"] = rango_prev_barra
    out["ret_prev"] = ret_prev_barra
    out["mid_prev"] = mid_prev_barra
    out["pos_en_rango"] = pos_en_rango
    out["en_ventana"] = ventana
    out["umbral_pos_rel"] = pos_rel
    return out


def generate_signals(df, hora_ini, ancho, pos_rel, hold_bars):
    ind = indicators(df, hora_ini, ancho, pos_rel, hold_bars)
    close = df["close"]

    cond_ventana = ind["en_ventana"] == 1
    cond_pos_baja = ind["pos_en_rango"] <= pos_rel
    cond_ret_neg = ind["ret_prev"] < 0

    entries = (cond_ventana & cond_pos_baja & cond_ret_neg).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    idx_pos = np.where(entries.values)[0]

    mid_prev_vals = ind["mid_prev"].values
    close_vals = close.values

    for i in idx_pos:
        limite = min(i + hold_bars, n - 1)
        salida_idx = limite
        for j in range(i + 1, limite + 1):
            mid = mid_prev_vals[j]
            if not np.isnan(mid) and close_vals[j] > mid:
                salida_idx = j
                break
        exits.iloc[salida_idx] = True

    return entries, exits