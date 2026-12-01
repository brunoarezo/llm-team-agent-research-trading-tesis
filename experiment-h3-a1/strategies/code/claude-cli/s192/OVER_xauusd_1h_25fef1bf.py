import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_cierre": (18, 22, "int"),
    "hora_salida": (2, 9, "int"),
    "ret_min": (-0.03, 0.005, "float"),
    "hora_apertura_us": (12, 16, "int"),
}


def indicators(df, hora_cierre, hora_salida, ret_min, hora_apertura_us):
    idx = df.index
    hour = idx.hour
    dow = idx.dayofweek  # lunes=0 ... domingo=6

    close = df["close"]

    # Retorno de la sesión americana previa: desde la barra de apertura de la
    # sesión US (hora_apertura_us) hasta la barra de cierre de NY (hora_cierre)
    # del mismo día natural, ya materializado en el cierre de esa barra.
    es_apertura_us = (hour == hora_apertura_us).astype(int)
    precio_apertura_us = close.where(hour == hora_apertura_us).ffill()

    ret_sesion_us = (close / precio_apertura_us) - 1.0

    out = pd.DataFrame(index=idx)
    out["hour"] = hour
    out["dow"] = dow
    out["precio_apertura_us"] = precio_apertura_us
    out["ret_sesion_us"] = ret_sesion_us
    return out


def generate_signals(df, hora_cierre, hora_salida, ret_min, hora_apertura_us):
    ind = indicators(df, hora_cierre, hora_salida, ret_min, hora_apertura_us)

    hour = ind["hour"]
    dow = ind["dow"]
    ret_sesion_us = ind["ret_sesion_us"]

    # Entrada: barra de cierre de NY, lunes a jueves, con retorno de la
    # sesión americana previa por encima del umbral mínimo (evita comprar
    # tras un desplome fuerte de la sesión US).
    es_dia_valido = (dow >= 0) & (dow <= 3)
    es_hora_cierre = hour == hora_cierre
    filtro_retorno = ret_sesion_us > ret_min

    entries = es_hora_cierre & es_dia_valido & filtro_retorno
    entries = entries.fillna(False)

    # Salida: barra de hora_salida del día natural siguiente (hold fijo de
    # una noche, sin condición discrecional).
    exits = (hour == hora_salida) & (~es_hora_cierre)
    exits = exits.fillna(False)

    entries = entries.reindex(df.index, fill_value=False)
    exits = exits.reindex(df.index, fill_value=False)

    return entries, exits