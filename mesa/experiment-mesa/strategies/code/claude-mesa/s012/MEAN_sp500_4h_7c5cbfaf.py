import pandas as pd
import numpy as np

PARAM_SPACE = {
    "j": (2, 10, "int"),
    "k_rev": (1.0, 2.5, "float"),
}


def indicators(df, j, k_rev):
    n = 6 * j
    close = df["close"]

    # Retorno de n barras (ancla = cierre de hace n barras, un punto, no un promedio)
    R = close / close.shift(n) - 1.0

    # Dispersion de esa misma serie de desplazamientos, solapada, sobre 400 barras previas
    sR = R.rolling(window=400, min_periods=400).std()

    # Marca de barra operable: horas de broker 04, 08, 12, 16, 20 (nunca 00:00)
    tradable_hour = df.index.hour.isin([4, 8, 12, 16, 20])
    tradable = pd.Series(tradable_hour.astype(float), index=df.index)

    out = pd.DataFrame(
        {
            "R": R,
            "sR": sR,
            "tradable": tradable,
        },
        index=df.index,
    )
    return out


def generate_signals(df, j, k_rev):
    n = 6 * j
    ind = indicators(df, j, k_rev)

    R = ind["R"]
    sR = ind["sR"]
    tradable = ind["tradable"] > 0.5

    condicion_reversion = R < (-k_rev * sR)
    condicion_dispersion_valida = sR > 0

    entries = condicion_reversion & condicion_dispersion_valida & tradable
    entries = entries.fillna(False)

    # Salida fija n barras despues de la entrada (n = 6*j, multiplo de la jornada
    # de 6 barras), por lo que la hora de salida coincide siempre con la hora de
    # entrada y nunca puede caer en la barra de las 00:00. El desplazamiento
    # posicional usa unicamente informacion ya conocida (la entrada ocurrida n
    # barras atras), nunca datos futuros. Si faltara la barra exacta por hueco
    # de datos, el shift posicional recae automaticamente sobre la siguiente
    # barra disponible, que por construccion de la grilla (multiplos de 6) es
    # tambien una barra operable.
    exits = entries.shift(n, fill_value=False)
    exits = exits.astype(bool)

    return entries, exits