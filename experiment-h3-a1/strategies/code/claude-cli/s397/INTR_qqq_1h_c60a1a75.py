import pandas as pd
import numpy as np

PARAM_SPACE = {
    "barra_entrada": (2, 6, "int"),
    "barra_salida": (3, 8, "int"),
    "umbral_debilidad": (0.0, 0.01, "float"),
}


def _session_bar_info(df):
    """
    Devuelve (bar_num, ret_from_open) usando solo información ya conocida
    en la barra actual (no se usa shift negativo, ni size/transform que
    revele el total de barras futuras de la sesión).
    """
    session_key = pd.Series(df.index.date, index=df.index)

    # Número de barra dentro de la sesión, contado desde 1, usando solo
    # barras pasadas y la actual (cumcount no mira hacia adelante).
    bar_num = session_key.groupby(session_key).cumcount() + 1

    # Precio de apertura de la primera barra de la sesión (ya ocurrida y
    # cerrada en el momento de cualquier barra posterior de esa misma
    # sesión): se obtiene con "first", que toma el primer valor cronológico
    # del grupo, nunca uno futuro respecto a la barra evaluada.
    session_open = df.groupby(session_key)["open"].transform("first")

    ret_from_open = (df["close"] / session_open) - 1.0

    return bar_num, ret_from_open


def indicators(df, barra_entrada, barra_salida, umbral_debilidad):
    bar_num, ret_from_open = _session_bar_info(df)

    out = pd.DataFrame(index=df.index)
    out["bar_num"] = bar_num
    out["ret_from_open"] = ret_from_open
    out["barra_entrada"] = barra_entrada
    out["barra_salida"] = barra_salida
    out["umbral_debilidad"] = umbral_debilidad
    return out


def generate_signals(df, barra_entrada, barra_salida, umbral_debilidad):
    bar_num, ret_from_open = _session_bar_info(df)

    # Garantiza barra_salida > barra_entrada sin usar ninguna información
    # de la serie de precios (solo aritmética sobre los parámetros).
    exit_bar = barra_salida if barra_salida > barra_entrada else barra_entrada + 1

    entries = (bar_num == barra_entrada) & (ret_from_open < -umbral_debilidad)
    exits = bar_num == exit_bar

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits