import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (14, 22, "int"),
    "hora_salida": (0, 9, "int"),
    "n_sesion": (10, 40, "int"),
    "mult_rango": (1.0, 5.0, "float"),
}


def indicators(df, hora_entrada, hora_salida, n_sesion, mult_rango):
    high = df["high"]
    low = df["low"]

    # Rango de las últimas n_sesion barras (usa solo información pasada/actual)
    rango_sesion = (
        high.rolling(window=n_sesion, min_periods=n_sesion).max()
        - low.rolling(window=n_sesion, min_periods=n_sesion).min()
    )

    # Mediana móvil del rango sobre las últimas 100 observaciones (sin centrar)
    mediana_rango = rango_sesion.rolling(window=100, min_periods=10).median()

    ratio_rango = rango_sesion / mediana_rango

    hora = pd.Series(df.index.hour, index=df.index)

    out = pd.DataFrame(
        {
            "rango_sesion": rango_sesion,
            "mediana_rango": mediana_rango,
            "ratio_rango": ratio_rango,
            "hora": hora,
        },
        index=df.index,
    )

    return out


def generate_signals(df, hora_entrada, hora_salida, n_sesion, mult_rango):
    ind = indicators(df, hora_entrada, hora_salida, n_sesion, mult_rango)

    hora = pd.Series(df.index.hour, index=df.index)

    # Filtro de calidad: no entrar si el rango previo se disparó respecto a su mediana.
    # Si no hay suficiente historia (NaN), se permite la entrada por defecto.
    filtro_ok = (ind["ratio_rango"] <= mult_rango)
    filtro_ok = filtro_ok.fillna(True)

    entradas = (hora == hora_entrada) & filtro_ok
    salidas = (hora == hora_salida)

    entradas = pd.Series(entradas, index=df.index).fillna(False).astype(bool)
    salidas = pd.Series(salidas, index=df.index).fillna(False).astype(bool)

    return entradas, salidas