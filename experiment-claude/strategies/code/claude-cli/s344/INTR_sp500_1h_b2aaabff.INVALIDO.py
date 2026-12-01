import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "caida_min": (0.003, 0.025, "float"),   # caida minima de la sesion completa (ej. 0.01 = 1%)
    "ma_n": (10, 60, "int"),                  # periodo de la SMA de estructura (en barras de 1h)
    "hora_cierre": (13, 17, "int"),           # hora (0-23) de la barra que cierra la sesion de EE.UU.
    "salida_barras": (1, 6, "int"),           # n-esima barra de la sesion siguiente en la que se sale
    "hold_max": (5, 40, "int"),               # maximo de barras en posicion antes de salida forzada
}


def _session_building_blocks(df, ma_n, hora_cierre):
    """Calcula, de forma puramente causal, los bloques necesarios para
    identificar sesiones, su apertura y la posicion de cada barra dentro
    de su sesion."""
    session_date = pd.Series(df.index.date, index=df.index)

    # posicion de la barra dentro de su sesion (1 = primera barra de la sesion)
    bar_in_session = df.groupby(session_date).cumcount() + 1

    # open de la primera barra de cada sesion: valor ya conocido (ocurrio
    # antes o en la misma barra), nunca informacion futura
    session_open = df.groupby(session_date)["open"].transform("first")

    # la barra que consideramos "cierre de sesion" se identifica solo con
    # su propio timestamp (hora conocida en el momento en que la barra cierra)
    is_close_bar = (df.index.hour == hora_cierre).astype(int)

    sma = df["close"].rolling(ma_n, min_periods=ma_n).mean()

    return session_date, bar_in_session, session_open, is_close_bar, sma


def indicators(df, caida_min, ma_n, hora_cierre, salida_barras, hold_max):
    session_date, bar_in_session, session_open, is_close_bar, sma = _session_building_blocks(
        df, ma_n, hora_cierre
    )

    session_return = df["close"] / session_open - 1.0

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["session_open"] = session_open
    out["session_return"] = session_return
    out["bar_in_session"] = bar_in_session.astype(float)
    out["is_close_bar"] = is_close_bar.astype(float)
    # umbrales expuestos como referencia continua (no son la senal final)
    out["caida_min_umbral"] = -float(caida_min)
    out["salida_barras_objetivo"] = float(salida_barras)
    out["hold_max_limite"] = float(hold_max)
    return out


def generate_signals(df, caida_min, ma_n, hora_cierre, salida_barras, hold_max):
    session_date, bar_in_session, session_open, is_close_bar, sma = _session_building_blocks(
        df, ma_n, hora_cierre
    )

    session_return = df["close"] / session_open - 1.0

    cond_close_bar = is_close_bar.astype(bool)
    cond_caida = session_return < -caida_min
    cond_estructura = (df["close"] > sma) & sma.notna()

    cond_entry = cond_close_bar & cond_caida & cond_estructura

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    session_vals = session_date.values
    bar_in_session_vals = bar_in_session.values
    cond_entry_vals = cond_entry.values

    in_position = False
    bars_held = 0
    entry_session = None

    for i in range(n):
        exited_this_bar = False

        if in_position:
            bars_held += 1
            new_session = session_vals[i] != entry_session
            reached_target = new_session and (bar_in_session_vals[i] == salida_barras)
            forced = bars_held >= hold_max

            if reached_target or forced:
                exits.iat[i] = True
                in_position = False
                exited_this_bar = True

        if (not in_position) and cond_entry_vals[i] and not exited_this_bar:
            entries.iat[i] = True
            in_position = True
            bars_held = 0
            entry_session = session_vals[i]

    return entries, exits