import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "g_in": (0.3, 2.5, "float"),
    "stop_atr": (0.5, 4.0, "float"),
    "max_hold_bars": (1, 12, "int"),
}


def _session_id(index):
    return pd.Series(index.date, index=index)


def _atr(df, atr_n):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(atr_n, min_periods=atr_n).mean()


def indicators(df, atr_n, g_in, stop_atr, max_hold_bars):
    atr = _atr(df, atr_n)
    sess = _session_id(df.index)
    is_first_bar = sess.ne(sess.shift(1)).fillna(True)

    prev_session_close = df["close"].where(is_first_bar).ffill().shift(1)

    session_open = df["open"].where(is_first_bar).ffill()

    gap = (session_open - prev_session_close) / atr

    bar_pos_in_session = sess.groupby(sess).cumcount()
    bar_pos_in_session = pd.Series(bar_pos_in_session.values, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["prev_session_close"] = prev_session_close
    out["session_open"] = session_open
    out["gap"] = gap
    out["bar_pos_in_session"] = bar_pos_in_session
    out["is_first_bar"] = is_first_bar
    return out


def generate_signals(df, atr_n, g_in, stop_atr, max_hold_bars):
    ind = indicators(df, atr_n, g_in, stop_atr, max_hold_bars)

    sess = _session_id(df.index)
    atr = ind["atr"]
    gap = ind["gap"]
    prev_session_close = ind["prev_session_close"]
    bar_pos = ind["bar_pos_in_session"]
    is_first_bar = ind["is_first_bar"]

    # Condición de entrada: hueco bajista excesivo en la primera barra de la
    # sesión, con cierre por encima del mínimo de esa misma barra (rechazo de
    # caída adicional dentro de la barra), y dentro de las primeras
    # max_hold_bars barras de la sesión (ventana de entrada).
    range_bar = (df["high"] - df["low"]).replace(0, np.nan)
    close_above_low = (df["close"] - df["low"]) / range_bar > 0.0
    close_above_low = close_above_low.fillna(False)

    within_entry_window = bar_pos < max_hold_bars

    entries = (
        is_first_bar
        & (gap < -g_in)
        & close_above_low
        & within_entry_window
        & atr.notna()
        & prev_session_close.notna()
    )
    entries = entries.fillna(False)

    # Gestión de posición abierta día a día: cerrar al cerrar el hueco
    # (close >= cierre de la sesión anterior), al llegar al stop, o al
    # cambiar de sesión (sin overnight). Se simula secuencialmente porque la
    # salida depende de una entrada previa dentro de la misma sesión.
    n = len(df)
    closes = df["close"].values
    lows = df["low"].values
    sess_vals = sess.values
    atr_vals = atr.values
    entries_vals = entries.values
    target_vals = prev_session_close.values

    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan
    entry_session = None
    target_price = np.nan

    for i in range(n):
        if in_position:
            same_session = sess_vals[i] == entry_session
            stop_price = entry_price - stop_atr * entry_atr
            hit_target = closes[i] >= target_price
            hit_stop = lows[i] <= stop_price
            end_of_session = not same_session

            if hit_target or hit_stop or end_of_session:
                exits[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan
                entry_session = None
                target_price = np.nan

        if (not in_position) and entries_vals[i]:
            in_position = True
            entry_price = closes[i]
            entry_atr = atr_vals[i]
            entry_session = sess_vals[i]
            target_price = target_vals[i]

    exits = pd.Series(exits, index=df.index)

    return entries, exits