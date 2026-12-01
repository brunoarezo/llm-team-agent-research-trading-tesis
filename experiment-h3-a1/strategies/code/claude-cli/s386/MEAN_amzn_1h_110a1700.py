import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_cierre": (13, 20, "int"),
    "umbral_caida": (0.002, 0.02, "float"),
    "low_third_frac": (0.15, 0.5, "float"),
    "hold_bars": (1, 6, "int"),
}


def indicators(df, hora_cierre, umbral_caida, low_third_frac, hold_bars):
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Barra que representa el cierre de la sesión regular: se identifica
    # únicamente por la hora de su propio timestamp (conocida en el
    # instante en que la barra cierra, sin mirar la barra siguiente).
    es_ultima_barra = (df.index.hour == hora_cierre).astype(float)
    es_ultima_barra = pd.Series(es_ultima_barra, index=df.index)

    # Retorno de la última hora de la barra (solo con datos de la propia barra).
    ret_ultima_hora = close / open_ - 1.0

    # Posición del cierre dentro del rango de la barra.
    rango = (high - low).replace(0, np.nan)
    pos_en_rango = (close - low) / rango
    pos_en_rango = pos_en_rango.fillna(0.5)

    # Retorno acumulado del día hasta la barra actual: desde el open de la
    # primera barra de cada fecha hasta el close actual. Usa solo
    # información pasada y presente dentro del mismo día (groupby causal,
    # sin cumsum sobre la serie completa fuera del grupo del día).
    fecha = pd.Series(df.index.date, index=df.index)
    open_dia = open_.groupby(fecha).transform("first")
    retorno_dia_actual = close / open_dia - 1.0

    umbral_frac = pd.Series(low_third_frac, index=df.index)

    out = pd.DataFrame(
        {
            "es_ultima_barra": es_ultima_barra,
            "ret_ultima_hora": ret_ultima_hora,
            "pos_en_rango": pos_en_rango,
            "retorno_dia_actual": retorno_dia_actual,
            "low_third_frac": umbral_frac,
        },
        index=df.index,
    )
    return out


def generate_signals(df, hora_cierre, umbral_caida, low_third_frac, hold_bars):
    ind = indicators(df, hora_cierre, umbral_caida, low_third_frac, hold_bars)

    condicion_hora = ind["es_ultima_barra"] > 0.5
    condicion_caida_hora = ind["ret_ultima_hora"] < -umbral_caida
    condicion_tercio_inferior = ind["pos_en_rango"] < low_third_frac
    condicion_dia_negativo = ind["retorno_dia_actual"] < 0

    entries = (
        condicion_hora
        & condicion_caida_hora
        & condicion_tercio_inferior
        & condicion_dia_negativo
    )
    entries = entries.fillna(False)

    # Salida tras hold_bars barras: desplazamiento hacia adelante (shift
    # positivo), que solo usa información ya pasada en el momento de
    # evaluar cada barra, nunca datos futuros.
    exits = entries.shift(hold_bars)
    exits = exits.fillna(False).astype(bool)

    entries = entries.astype(bool)

    return entries, exits