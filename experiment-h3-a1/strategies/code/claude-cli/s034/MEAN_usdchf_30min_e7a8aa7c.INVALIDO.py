import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_sessions": (5, 40, "int"),
    "k_thresh": (0.5, 2.5, "float"),
    "h_stop": (0.5, 2.5, "float"),
    "mid_frac": (-0.4, 0.4, "float"),
}

_WIN_START = (15, 30)
_WIN_END = (17, 0)
_EXIT_TIME = (20, 0)


def _in_window(idx):
    h, m = idx.hour, idx.minute
    after_start = (h > _WIN_START[0]) | ((h == _WIN_START[0]) & (m >= _WIN_START[1]))
    before_end = (h < _WIN_END[0]) | ((h == _WIN_END[0]) & (m <= _WIN_END[1]))
    return after_start & before_end


def indicators(df, n_sessions, k_thresh, h_stop, mid_frac):
    idx = df.index
    close, high, low = df["close"], df["high"], df["low"]

    session = pd.Series(idx.date, index=idx)
    anchor_mask = (idx.hour == _WIN_START[0]) & (idx.minute == _WIN_START[1])
    window_end_mask = (idx.hour == _WIN_END[0]) & (idx.minute == _WIN_END[1])

    # precio ancla = cierre de la barra 15:30, propagado hacia delante SOLO dentro
    # de la misma sesion (nunca cruza a la sesion siguiente, nunca mira al futuro)
    anchor_price = close.where(anchor_mask).groupby(session).ffill()

    displacement = close - anchor_price

    # desplazamiento de la sesion en el cierre de la ventana (17:00), uno por sesion
    window_disp = displacement.where(window_end_mask).groupby(session).first()

    # media movil causal de |desplazamiento| de las N sesiones PREVIAS (shift(1)
    # excluye la sesion actual: nunca se usa el propio resultado del dia en curso)
    session_avg_abs = (
        window_disp.abs()
        .rolling(n_sessions, min_periods=max(3, n_sessions // 4))
        .mean()
        .shift(1)
    )
    avg_disp = session.map(session_avg_abs)

    midpoint = (high + low) / 2.0
    rng = high - low
    midpoint_ref = midpoint + mid_frac * rng
    threshold = k_thresh * avg_disp

    out = pd.DataFrame(index=idx)
    out["anchor_price"] = anchor_price
    out["displacement"] = displacement
    out["avg_disp"] = avg_disp
    out["threshold"] = threshold
    out["midpoint_ref"] = midpoint_ref
    out["in_window"] = _in_window(idx).astype(float)
    return out


def generate_signals(df, n_sessions, k_thresh, h_stop, mid_frac):
    ind = indicators(df, n_sessions, k_thresh, h_stop, mid_frac)
    idx = df.index

    close = df["close"].to_numpy()
    displacement = ind["displacement"].to_numpy()
    avg_disp = ind["avg_disp"].to_numpy()
    threshold = ind["threshold"].to_numpy()
    midpoint_ref = ind["midpoint_ref"].to_numpy()
    anchor_price = ind["anchor_price"].to_numpy()
    in_window = _in_window(idx).to_numpy()
    is_exit_time = ((idx.hour == _EXIT_TIME[0]) & (idx.minute == _EXIT_TIME[1])).to_numpy()
    session = idx.date

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan
    entered_this_session = False
    current_session = None

    for i in range(n):
        if session[i] != current_session:
            current_session = session[i]
            entered_this_session = False

        if in_position:
            stop_level = (
                entry_price - h_stop * avg_disp[i]
                if not math.isnan(avg_disp[i])
                else -np.inf
            )
            recovered = (not math.isnan(anchor_price[i])) and close[i] >= anchor_price[i]
            stopped = close[i] <= stop_level
            timed_out = bool(is_exit_time[i])

            if recovered or stopped or timed_out:
                exits[i] = True
                in_position = False
                entry_price = np.nan
            continue

        if (
            not entered_this_session
            and in_window[i]
            and not math.isnan(displacement[i])
            and not math.isnan(threshold[i])
            and displacement[i] < 0
            and abs(displacement[i]) > threshold[i]
            and close[i] > midpoint_ref[i]
        ):
            entries[i] = True
            in_position = True
            entry_price = close[i]
            entered_this_session = True

    return pd.Series(entries, index=idx), pd.Series(exits, index=idx)