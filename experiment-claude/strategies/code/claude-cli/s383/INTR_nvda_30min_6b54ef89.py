import numpy as np
import pandas as pd

PARAM_SPACE = {
    "entry_slot": (3, 9, "int"),
    "exit_slot": (9, 13, "int"),
    "atr_period": (7, 21, "int"),
    "stop_atr": (1.0, 4.0, "float"),
    "bars_per_session": (10, 16, "int"),
}


def _session_info(df, bars_per_session):
    # Índice de barra dentro de la sesión (0-based), asumiendo sesiones
    # completas y consecutivas de tamaño bars_per_session dentro del df.
    n = len(df)
    slot = np.arange(n) % bars_per_session
    session_id = np.arange(n) // bars_per_session
    return slot, session_id


def indicators(df, entry_slot, exit_slot, atr_period, stop_atr, bars_per_session):
    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]

    slot, session_id = _session_info(df, bars_per_session)
    slot_s = pd.Series(slot, index=df.index)
    session_id_s = pd.Series(session_id, index=df.index)

    # Open de la sesión: primer open de cada sesión, propagado con ffill
    # (solo usa barras ya vistas dentro de la sesión).
    session_open = open_.groupby(session_id_s).transform("first")

    # Retorno acumulado de la sesión hasta la barra actual (cerrada).
    session_cum_return = (close - session_open) / session_open

    # ATR(14) causal, sin lookahead.
    prev_close = close.shift(1)
    tr1 = (high - low).abs()
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = true_range.rolling(window=atr_period, min_periods=atr_period).mean()

    out = pd.DataFrame(index=df.index)
    out["slot"] = slot_s.values
    out["session_id"] = session_id_s.values
    out["session_open"] = session_open
    out["session_cum_return"] = session_cum_return
    out["atr"] = atr
    return out


def generate_signals(df, entry_slot, exit_slot, atr_period, stop_atr, bars_per_session):
    close = df["close"]
    ind = indicators(df, entry_slot, exit_slot, atr_period, stop_atr, bars_per_session)

    slot = ind["slot"]
    session_cum_return = ind["session_cum_return"]
    atr = ind["atr"]

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    slot_vals = slot.to_numpy()
    cum_ret_vals = session_cum_return.to_numpy()
    close_vals = close.to_numpy()
    atr_vals = atr.to_numpy()

    in_position = False
    entry_price = np.nan
    stop_price = np.nan

    for i in range(n):
        s = slot_vals[i]

        if in_position:
            # Stop de volatilidad.
            if not np.isnan(stop_price) and close_vals[i] <= stop_price:
                exits[i] = True
                in_position = False
                entry_price = np.nan
                stop_price = np.nan
                continue
            # Salida programada por slot de sesión, o si la sesión termina
            # (nuevo slot menor al anterior, indicando cambio de sesión) sin
            # haber alcanzado exit_slot todavía.
            if s >= exit_slot:
                exits[i] = True
                in_position = False
                entry_price = np.nan
                stop_price = np.nan
                continue
            if i + 1 < n and slot_vals[i + 1] < s:
                # Último bar de la sesión disponible: forzar salida, nunca
                # mantener posición overnight.
                exits[i] = True
                in_position = False
                entry_price = np.nan
                stop_price = np.nan
                continue
            continue

        # No en posición: evaluar entrada.
        if s == entry_slot and not np.isnan(cum_ret_vals[i]) and cum_ret_vals[i] < 0:
            entries[i] = True
            in_position = True
            entry_price = close_vals[i]
            a = atr_vals[i]
            if not np.isnan(a):
                stop_price = entry_price - stop_atr * a
            else:
                stop_price = np.nan

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s