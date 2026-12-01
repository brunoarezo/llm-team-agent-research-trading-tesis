import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_barras_sesion": (2, 6, "int"),
    "k_ret": (0.3, 2.5, "float"),
    "n_std": (5, 60, "int"),
    "hold_bars": (2, 10, "int"),
}


def indicators(df, n_barras_sesion, k_ret, n_std, hold_bars):
    dates = df.index.normalize()

    # apertura de la sesión de contado (primera barra del día, ya conocida
    # en cualquier barra posterior del mismo día -> no usa información futura)
    session_open = df.groupby(dates)["open"].transform("first")
    session_ret_so_far = df["close"] / session_open - 1.0

    # posición de la barra dentro de la sesión (0 = primera barra del día)
    pos_dia = df.groupby(dates).cumcount()
    is_last_bar = pos_dia == (n_barras_sesion - 1)

    # retorno final de cada sesión ya cerrada, uno por día calendario
    daily_final = session_ret_so_far.where(is_last_bar).groupby(dates).last()
    # desviación típica de las últimas n_std sesiones ANTERIORES (shift(1)
    # excluye la propia sesión en curso, evitando usar su propio resultado)
    daily_std = daily_final.rolling(n_std).std().shift(1)

    std_bcast = pd.Series(dates.map(daily_std), index=df.index)
    umbral = k_ret * std_bcast

    out = pd.DataFrame(index=df.index)
    out["session_ret_so_far"] = session_ret_so_far
    out["pos_dia"] = pos_dia.astype(float)
    out["is_last_bar"] = is_last_bar.astype(float)
    out["daily_std"] = std_bcast
    out["umbral"] = umbral
    return out


def generate_signals(df, n_barras_sesion, k_ret, n_std, hold_bars):
    ind = indicators(df, n_barras_sesion, k_ret, n_std, hold_bars)

    is_last_bar = ind["is_last_bar"] > 0.5
    sin_impulso = ind["session_ret_so_far"].abs() < ind["umbral"]
    entries = (is_last_bar & sin_impulso).fillna(False)

    pos_dia = ind["pos_dia"]
    session_reopen = pos_dia == 0

    entry_num = entries.astype(int).cumsum()
    has_entry_yet = entry_num > 0
    bars_since_entry = df.groupby(entry_num).cumcount()

    hold_exit = has_entry_yet & (bars_since_entry >= hold_bars)
    exits = (session_reopen | hold_exit) & has_entry_yet
    exits = exits.fillna(False)

    return entries.astype(bool), exits.astype(bool)