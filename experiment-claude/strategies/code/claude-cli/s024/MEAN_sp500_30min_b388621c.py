import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_or_bars": (2, 6, "int"),
    "k_break": (0.2, 2.0, "float"),
    "m_stop": (0.5, 3.0, "float"),
    "atr_period": (7, 28, "int"),
    "session_bars": (10, 16, "int"),
}


def _session_id(df):
    # Identifica cada sesión de EE. UU. por su fecha de calendario del índice.
    return pd.Series(df.index.date, index=df.index)


def _atr(df, atr_period):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(atr_period, min_periods=atr_period).mean()


def indicators(df, n_or_bars, k_break, m_stop, atr_period, session_bars):
    session = _session_id(df)
    atr = _atr(df, atr_period)

    # Posición de la barra dentro de su sesión (0-based), usando solo datos pasados/actuales.
    bar_in_session = df.groupby(session).cumcount()

    # Máximo y mínimo del rango de apertura, calculados de forma expansiva y
    # congelados una vez completadas las primeras n_or_bars barras (sin mirar al futuro).
    is_or_bar = bar_in_session < n_or_bars
    or_high_running = df["high"].where(is_or_bar).groupby(session).cummax()
    or_low_running = df["low"].where(is_or_bar).groupby(session).cummin()
    # Propagar hacia adelante el valor congelado en la última barra del rango de apertura.
    or_high = or_high_running.groupby(session).ffill()
    or_low = or_low_running.groupby(session).ffill()

    or_mid = (or_high + or_low) / 2.0
    or_complete = bar_in_session >= n_or_bars

    dist_below_low = (or_low - df["low"]) / atr.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["session_id"] = session.astype(str)
    out["bar_in_session"] = bar_in_session
    out["atr"] = atr
    out["or_high"] = or_high
    out["or_low"] = or_low
    out["or_mid"] = or_mid
    out["or_complete"] = or_complete
    out["dist_below_low_atr"] = dist_below_low
    out["session_bars_param"] = session_bars
    return out


def generate_signals(df, n_or_bars, k_break, m_stop, atr_period, session_bars):
    ind = indicators(df, n_or_bars, k_break, m_stop, atr_period, session_bars)

    session = pd.Series(df.index.date, index=df.index)
    bar_in_session = ind["bar_in_session"]

    or_low = ind["or_low"]
    or_mid = ind["or_mid"]
    or_complete = ind["or_complete"]
    dist_below_low_atr = ind["dist_below_low_atr"]

    # Barra de rechazo: perfora el mínimo del rango de apertura por más de
    # k_break * ATR pero cierra por encima de su propio mínimo de barra.
    pierced = dist_below_low_atr > k_break
    rejection = df["close"] > df["low"]
    raw_entry_cond = or_complete & pierced & rejection & (df["low"] < or_low)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entry_price = np.nan
    stop_level = np.nan
    in_position = False
    already_entered_this_session = False
    current_session = None

    session_vals = session.values
    bar_in_session_vals = bar_in_session.values
    raw_entry_vals = raw_entry_cond.values
    close_vals = df["close"].values
    low_vals = df["low"].values
    or_mid_vals = or_mid.values
    atr_vals = ind["atr"].values
    session_bars_target = int(session_bars)

    entries_arr = np.zeros(len(df), dtype=bool)
    exits_arr = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        sess = session_vals[i]
        if sess != current_session:
            # Nueva sesión: resetear estado de entrada única.
            current_session = sess
            already_entered_this_session = False
            if in_position:
                # Salida forzosa por tiempo al cambiar de sesión.
                exits_arr[i - 1] = True if i > 0 else exits_arr[i]
                in_position = False
                entry_price = np.nan
                stop_level = np.nan

        if in_position:
            mid = or_mid_vals[i]
            atr_now = atr_vals[i]
            stop_hit = (not np.isnan(stop_level)) and (low_vals[i] <= stop_level)
            reverted = (not np.isnan(mid)) and (close_vals[i] >= mid)
            # Salida forzosa por tiempo: fin de la ventana de sesión definida.
            time_exit = bar_in_session_vals[i] >= session_bars_target - 1

            if stop_hit or reverted or time_exit:
                exits_arr[i] = True
                in_position = False
                entry_price = np.nan
                stop_level = np.nan
        else:
            if (
                not already_entered_this_session
                and raw_entry_vals[i]
                and not np.isnan(atr_vals[i])
            ):
                entries_arr[i] = True
                in_position = True
                already_entered_this_session = True
                entry_price = close_vals[i]
                stop_level = entry_price - m_stop * atr_vals[i]

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits