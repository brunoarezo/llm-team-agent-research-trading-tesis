import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_bars": (3, 8, "int"),
    "vol_mult": (1.2, 3.0, "float"),
    "vol_n": (10, 40, "int"),
    "bars_per_session": (5, 9, "int"),
}


def _session_position(n, bars_per_session):
    # posición de la barra dentro de la sesión (0 = primera barra del día)
    idx = np.arange(n)
    return idx % bars_per_session


def indicators(df, dia_bars, vol_mult, vol_n, bars_per_session):
    n = len(df)
    pos = _session_position(n, bars_per_session)
    pos_s = pd.Series(pos, index=df.index)

    is_last_bar = pos_s == (bars_per_session - 1)
    is_first_bar = pos_s == 0

    # retorno acumulado de las últimas dia_bars barras (todas cerradas, incluida la actual)
    session_cum_ret = df["close"] / df["close"].shift(dia_bars) - 1.0

    # volumen relativo respecto a su media móvil
    vol_ma = df["volume"].rolling(vol_n, min_periods=vol_n).mean()
    vol_ratio = df["volume"] / vol_ma

    out = pd.DataFrame(index=df.index)
    out["session_pos"] = pos_s
    out["is_last_bar"] = is_last_bar.astype(float)
    out["is_first_bar"] = is_first_bar.astype(float)
    out["session_cum_ret"] = session_cum_ret
    out["vol_ratio"] = vol_ratio
    return out


def generate_signals(df, dia_bars, vol_mult, vol_n, bars_per_session):
    ind = indicators(df, dia_bars, vol_mult, vol_n, bars_per_session)

    is_last_bar = ind["is_last_bar"] == 1.0
    is_first_bar = ind["is_first_bar"] == 1.0

    weak_close = ind["session_cum_ret"] < 0.0
    vol_confirm = ind["vol_ratio"] > vol_mult

    entries = is_last_bar & weak_close & vol_confirm
    entries = entries.fillna(False)

    exits = is_first_bar.fillna(False)
    # nunca salir en la misma barra en la que se entra
    exits = exits & (~entries)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits