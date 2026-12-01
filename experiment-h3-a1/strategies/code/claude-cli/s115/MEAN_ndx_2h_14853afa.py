import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "z_entry": (0.5, 3.0, "float"),
    "sigma_n": (50, 150, "int"),
    "trend_n": (100, 300, "int"),
    "hold_max": (2, 6, "int"),
}


def _session_day(index):
    return pd.Series(index.date, index=index)


def indicators(df, z_entry, sigma_n, trend_n, hold_max):
    close = df["close"]
    open_ = df["open"]

    day = _session_day(df.index)

    # Primer open de cada día (apertura de sesión), conocido desde esa barra en adelante.
    session_open = open_.groupby(day).transform("first")

    # Retorno intradía acumulado hasta la barra actual (log close actual - log open de sesión).
    ret_dia = np.log(close) - np.log(session_open)

    # sigma de los retornos de 2h (barra a barra), usando solo información pasada.
    bar_ret = np.log(close) - np.log(close.shift(1))
    sigma = bar_ret.rolling(sigma_n, min_periods=sigma_n).std()

    ret_dia_norm = ret_dia / sigma

    # Media de tendencia (régimen de gamma larga).
    trend_ma = close.rolling(trend_n, min_periods=trend_n).mean()

    # Mínimo del día hasta la barra actual (para el stop estructural), y open/low del día.
    day_low_so_far = df["low"].groupby(day).transform("cummin")

    out = pd.DataFrame(index=df.index)
    out["ret_dia"] = ret_dia
    out["sigma"] = sigma
    out["ret_dia_norm"] = ret_dia_norm
    out["trend_ma"] = trend_ma
    out["session_open"] = session_open
    out["day_low_so_far"] = day_low_so_far
    out["entry_threshold"] = -z_entry * sigma
    return out


def generate_signals(df, z_entry, sigma_n, trend_n, hold_max):
    close = df["close"]
    ind = indicators(df, z_entry, sigma_n, trend_n, hold_max)

    day = _session_day(df.index)
    # Posición de la barra dentro de su día (0 = primera barra de la sesión).
    bar_pos = day.groupby(day).cumcount()
    # Tamaño (nº de barras) de cada día completo, para identificar la penúltima barra de la sesión.
    day_size = day.groupby(day).transform("size")

    # Barra de "hora de entrada" = penúltima barra de la sesión de ese día.
    is_entry_bar = (bar_pos == (day_size - 2))

    valid = ind["sigma"].notna() & ind["trend_ma"].notna()

    cond_caida = ind["ret_dia"] <= ind["entry_threshold"]
    cond_trend = close > ind["trend_ma"]

    raw_entry = is_entry_bar & valid & cond_caida & cond_trend

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entry_day_open = None
    entry_day_low = None
    entry_idx_pos = None
    in_position = False

    close_vals = close.values
    ind_ret_dia = ind["ret_dia"].values
    ind_session_open = ind["session_open"].values
    raw_entry_vals = raw_entry.values

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx_pos
            recovered = close_vals[i] >= entry_day_open
            stopped = close_vals[i] < entry_day_low
            expired = bars_held >= hold_max

            if recovered or stopped or expired:
                exits.iloc[i] = True
                in_position = False
                entry_day_open = None
                entry_day_low = None
                entry_idx_pos = None
            continue

        if raw_entry_vals[i]:
            entries.iloc[i] = True
            in_position = True
            entry_day_open = ind_session_open[i]
            entry_day_low = ind["day_low_so_far"].values[i]
            entry_idx_pos = i

    return entries, exits