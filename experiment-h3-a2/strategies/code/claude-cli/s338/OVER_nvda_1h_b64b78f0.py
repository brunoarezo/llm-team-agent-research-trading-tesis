import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hold_bars": (1, 6, "int"),
    "max_ret_intradia": (-0.02, 0.03, "float"),
    "bars_por_dia": (5, 9, "int"),
}


def _bar_pos(df, bars_por_dia):
    # Posición de cada barra dentro de su día de sesión (0 = primera barra del día)
    day = df.index.normalize()
    pos = df.groupby(day).cumcount()
    return pos, day


def indicators(df, hold_bars, max_ret_intradia, bars_por_dia):
    pos, day = _bar_pos(df, bars_por_dia)

    close = df["close"]
    open_ = df["open"]

    # Apertura de la primera barra del día (conocida en cuanto empieza el día)
    first_open = open_.groupby(day).transform("first")

    # Retorno intradía acumulado desde la apertura del día hasta el cierre de la barra actual
    ret_intradia = close / first_open - 1.0

    # Marca de última barra de la sesión (día): pos == bars_por_dia - 1
    is_last_bar = (pos == (bars_por_dia - 1)).astype(float)

    # Marca de barra número hold_bars-1 desde el inicio del día siguiente (para referencia visual)
    is_exit_bar = (pos == (hold_bars - 1)).astype(float)

    out = pd.DataFrame(index=df.index)
    out["bar_pos"] = pos.astype(float)
    out["ret_intradia"] = ret_intradia
    out["is_last_bar"] = is_last_bar
    out["is_exit_bar"] = is_exit_bar
    out["max_ret_intradia_param"] = float(max_ret_intradia)
    return out


def generate_signals(df, hold_bars, max_ret_intradia, bars_por_dia):
    pos, day = _bar_pos(df, bars_por_dia)

    close = df["close"]
    open_ = df["open"]
    first_open = open_.groupby(day).transform("first")
    ret_intradia = close / first_open - 1.0

    is_last_bar = (pos == (bars_por_dia - 1))
    is_exit_bar = (pos == (hold_bars - 1))

    # Entrada: cierre de la última barra del día, si el retorno intradía de ese
    # mismo día (ya conocido, pues se calcula con datos hasta la barra actual)
    # es menor que el umbral.
    entries = is_last_bar & (ret_intradia < max_ret_intradia)

    # Salida: cierre de la barra hold_bars-ésima (posición hold_bars-1) de
    # cualquier día. Como la entrada solo ocurre en la última barra del día,
    # la siguiente barra marcada como exit_bar tras una entrada corresponde
    # a la sesión siguiente.
    exits = is_exit_bar

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits