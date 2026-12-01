import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (6, 20, "int"),
    "ventana_horas": (1, 6, "int"),
    "umbral_ret": (-0.05, -0.001, "float"),
    "hora_salida": (6, 20, "int"),
}


def indicators(df, hora_entrada, ventana_horas, umbral_ret, hora_salida):
    close = df["close"]
    idx = df.index

    dow = pd.Series(idx.dayofweek, index=idx)   # 0=lunes ... 6=domingo
    hour = pd.Series(idx.hour, index=idx)

    # Precio de anclaje: último cierre del viernes a las 21h UTC, propagado
    # hacia adelante (solo usa información pasada -> no hay lookahead).
    anchor_mask = (dow == 4) & (hour == 21)
    anchor_price = close.where(anchor_mask).ffill()

    # Retorno acumulado desde el anclaje del viernes hasta la barra actual.
    ret_weekend = close / anchor_price - 1.0

    out = pd.DataFrame(index=idx)
    out["dow"] = dow
    out["hour"] = hour
    out["anchor_price"] = anchor_price
    out["ret_weekend"] = ret_weekend
    return out


def generate_signals(df, hora_entrada, ventana_horas, umbral_ret, hora_salida):
    ind = indicators(df, hora_entrada, ventana_horas, umbral_ret, hora_salida)

    dow = ind["dow"]
    hour = ind["hour"]
    ret_weekend = ind["ret_weekend"]

    hora_fin_ventana = hora_entrada + ventana_horas

    is_domingo = dow == 6
    en_ventana_entrada = (hour >= hora_entrada) & (hour <= hora_fin_ventana)
    ret_bajo_umbral = ret_weekend <= umbral_ret

    entries = is_domingo & en_ventana_entrada & ret_bajo_umbral
    entries = entries.fillna(False)

    is_lunes = dow == 0
    en_ventana_salida = hour >= hora_salida

    exits = is_lunes & en_ventana_salida
    exits = exits.fillna(False)

    return entries, exits