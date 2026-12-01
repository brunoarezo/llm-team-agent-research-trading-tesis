import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_ini_eu": (6, 9, "int"),
    "hora_entrada": (12, 15, "int"),
    "hora_salida": (15, 18, "int"),
    "umbral_ret": (0.1, 1.5, "float"),
    "hold_stop": (2, 8, "int"),
}


def _rango_medio(df, ventana=20):
    rango = (df["high"] - df["low"]).rolling(ventana, min_periods=ventana).mean()
    return rango.shift(1)


def indicators(df, hora_ini_eu, hora_entrada, hora_salida, umbral_ret, hold_stop):
    horas = df.index.hour

    open_dia = df["open"].groupby(df.index.normalize()).transform("first")

    precio_ini_eu = df["open"].where(horas == hora_ini_eu)
    precio_ini_eu = precio_ini_eu.groupby(df.index.normalize()).transform(
        lambda s: s.ffill()
    )

    precio_prev = df["close"].shift(1)

    ret_tramo_eu = (precio_prev - precio_ini_eu) / precio_ini_eu

    rango_medio = _rango_medio(df, 20)
    umbral_precio = umbral_ret * rango_medio / precio_ini_eu.replace(0, np.nan)

    minimo_previo = df["low"].shift(1).rolling(hold_stop, min_periods=hold_stop).min()

    out = pd.DataFrame(index=df.index)
    out["hora"] = horas
    out["precio_ini_eu"] = precio_ini_eu
    out["ret_tramo_eu"] = ret_tramo_eu
    out["umbral_precio"] = umbral_precio
    out["minimo_previo"] = minimo_previo
    return out


def generate_signals(df, hora_ini_eu, hora_entrada, hora_salida, umbral_ret, hold_stop):
    ind = indicators(df, hora_ini_eu, hora_entrada, hora_salida, umbral_ret, hold_stop)
    horas = df.index.hour

    en_hora_entrada = horas == hora_entrada
    condicion_continuacion = ind["ret_tramo_eu"] > ind["umbral_precio"]

    entries = (en_hora_entrada & condicion_continuacion).fillna(False)

    salida_hora = horas == hora_salida
    salida_stop = df["close"] < ind["minimo_previo"]

    exits = (salida_hora | salida_stop).fillna(False)

    return entries, exits