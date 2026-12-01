import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_entrada": (10, 15, "int"),   # hora de la barra de entrada (inicio solapamiento Londres-NY)
    "hora_salida": (16, 21, "int"),    # hora de la barra de salida (mismo día)
    "hora_ref": (0, 6, "int"),         # hora de referencia del cierre de la ventana asiática
    "umbral": (-1.0, 1.0, "float"),    # umbral (%) sobre el retorno asiático para disparar la entrada
}


def _asian_return(df, hora_entrada, hora_ref):
    """
    Calcula, para cada barra, el retorno (%) desde el cierre de la hora_ref
    hasta el cierre de la hora_entrada, propagado únicamente hacia adelante
    dentro de cada día (sin usar información futura).
    """
    hour = df.index.hour
    day_key = df.index.normalize()
    close = df["close"]

    # Precio de referencia: solo conocido a partir de la barra hora_ref de cada día.
    ref_raw = close.where(hour == hora_ref)
    ref_price = ref_raw.groupby(day_key).ffill()

    # Precio de entrada: solo conocido a partir de la barra hora_entrada de cada día.
    entry_raw = close.where(hour == hora_entrada)
    entry_price = entry_raw.groupby(day_key).ffill()

    asian_return = (entry_price / ref_price - 1.0) * 100.0

    return hour, ref_price, entry_price, asian_return


def indicators(df, hora_entrada, hora_salida, hora_ref, umbral):
    hora_entrada = int(round(hora_entrada))
    hora_salida = int(round(hora_salida))
    hora_ref = int(round(hora_ref))

    hour, ref_price, entry_price, asian_return = _asian_return(df, hora_entrada, hora_ref)

    out = pd.DataFrame(index=df.index)
    out["hour"] = hour
    out["ref_price"] = ref_price
    out["entry_price"] = entry_price
    out["asian_return_pct"] = asian_return
    out["umbral"] = umbral
    out["hora_salida"] = hora_salida
    return out


def generate_signals(df, hora_entrada, hora_salida, hora_ref, umbral):
    hora_entrada = int(round(hora_entrada))
    hora_salida = int(round(hora_salida))
    hora_ref = int(round(hora_ref))

    ind = indicators(df, hora_entrada, hora_salida, hora_ref, umbral)
    hour = df.index.hour

    is_entry_hour = pd.Series(hour == hora_entrada, index=df.index)
    is_exit_hour = pd.Series(hour == hora_salida, index=df.index)

    inventario_vendido = ind["asian_return_pct"].notna() & (ind["asian_return_pct"] < umbral)

    entries = (is_entry_hour & inventario_vendido).fillna(False)
    exits = is_exit_hour.fillna(False)

    return entries, exits