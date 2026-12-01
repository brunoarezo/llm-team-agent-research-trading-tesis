import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_len": (5, 30, "int"),
    "gap_k": (0.3, 2.0, "float"),
    "take_k": (0.3, 2.5, "float"),
    "stop_k": (0.5, 3.0, "float"),
}


def _session_id(index):
    # Cada fila del df pertenece a una sesión de Tokio; usamos la fecha
    # calendario del índice como identificador de sesión.
    return pd.Series(index.date, index=index)


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, atr_len, gap_k, take_k, stop_k):
    session = _session_id(df.index)

    tr = _true_range(df)
    atr = tr.rolling(atr_len, min_periods=atr_len).mean()

    # Marca de primera barra de cada sesión (usando solo datos pasados/actuales).
    is_first_bar = session != session.shift(1)

    # Cierre de la sesión anterior: último close antes de que cambie la sesión,
    # propagado hacia adelante sin usar información futura (ffill solo hacia atrás).
    prev_session_close = df["close"].where(is_first_bar.shift(1, fill_value=False).shift(-0) == False, np.nan)
    # Construcción explícita: para cada barra, el close de la sesión anterior
    # es el último close observado justo antes de que empezara la sesión actual.
    last_close_before_session_change = df["close"].shift(1).where(is_first_bar, np.nan).ffill()
    prev_session_close = last_close_before_session_change

    atr_first = atr.where(is_first_bar, np.nan).ffill()

    gap = (df["open"] - prev_session_close) / atr_first
    gap = gap.where(is_first_bar, np.nan)

    mid_bar = (df["high"] + df["low"]) / 2.0
    absorption = df["close"] - mid_bar  # positivo => cierre por encima del punto medio

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["is_first_bar"] = is_first_bar
    out["prev_session_close"] = prev_session_close
    out["gap"] = gap
    out["mid_bar"] = mid_bar
    out["absorption"] = absorption
    out["session"] = session
    return out


def generate_signals(df, atr_len, gap_k, take_k, stop_k):
    ind = indicators(df, atr_len, gap_k, take_k, stop_k)

    session = ind["session"]
    is_first_bar = ind["is_first_bar"]
    gap = ind["gap"]
    absorption = ind["absorption"]
    atr = ind["atr"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entry_price = np.nan
    entry_low = np.nan
    entry_atr = np.nan
    in_position = False
    entered_this_session = False

    session_vals = session.values
    is_first_vals = is_first_bar.values
    gap_vals = gap.values
    absorption_vals = absorption.values
    atr_vals = atr.values
    open_vals = df["open"].values
    high_vals = df["high"].values
    low_vals = df["low"].values
    close_vals = df["close"].values

    for i in range(n):
        # Reset de bandera de "una entrada por sesión" al cambiar de sesión.
        if is_first_vals[i]:
            entered_this_session = False

        # Gestión de posición abierta (evaluada antes de posibles nuevas entradas).
        if in_position:
            hit_take = (not np.isnan(entry_atr)) and (
                close_vals[i] - entry_price >= take_k * entry_atr
            )
            hit_stop = (not np.isnan(entry_atr)) and (
                low_vals[i] <= entry_low - stop_k * entry_atr
            )
            # Salida de fin de sesión: si la próxima barra pertenece a otra
            # sesión (o es la última barra del df), cerramos aquí.
            is_last_of_session = (i == n - 1) or (session_vals[i + 1] != session_vals[i])

            if hit_take or hit_stop or is_last_of_session:
                exits.iloc[i] = True
                in_position = False
                entry_price = np.nan
                entry_low = np.nan
                entry_atr = np.nan

        # Evaluar entrada solo en la primera barra de la sesión, si aún no
        # hay posición abierta y no se ha entrado ya en esta sesión.
        if (
            is_first_vals[i]
            and not in_position
            and not entered_this_session
            and not np.isnan(gap_vals[i])
            and not np.isnan(atr_vals[i])
            and atr_vals[i] > 0
        ):
            gap_condition = gap_vals[i] < -gap_k
            absorption_condition = absorption_vals[i] > 0
            if gap_condition and absorption_condition:
                entries.iloc[i] = True
                in_position = True
                entered_this_session = True
                entry_price = close_vals[i]
                entry_low = low_vals[i]
                entry_atr = atr_vals[i]

    return entries, exits