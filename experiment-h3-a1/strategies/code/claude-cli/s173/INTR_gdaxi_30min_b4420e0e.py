import numpy as np
import pandas as pd

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "g_min": (0.3, 2.5, "float"),
    "hold_bars": (4, 12, "int"),
    "stop_atr": (0.5, 3.0, "float"),
}


def _session_id(idx):
    # Identificador de sesión europea de contado: se resetea con cada nuevo día.
    return idx.normalize()


def indicators(df, atr_n, g_min, hold_bars, stop_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    day = _session_id(df.index)
    is_first_of_day = day.to_series(index=df.index) != day.to_series(index=df.index).shift(1)

    # close de la última barra de la sesión anterior y ATR de esa última barra,
    # ambos referidos (shift(1)) a la barra anterior a la primera del día.
    prev_session_close = close.shift(1)
    atr_prev = atr.shift(1)

    gap = (open_ - prev_session_close) / atr_prev.replace(0, np.nan)

    bar_range = (high - low).replace(0, np.nan)
    close_pos_in_range = (close - low) / bar_range

    out = pd.DataFrame(
        {
            "atr": atr,
            "is_first_of_day": is_first_of_day,
            "gap": gap,
            "close_pos_in_range": close_pos_in_range,
            "prev_session_close": prev_session_close,
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_n, g_min, hold_bars, stop_atr):
    n = len(df)
    high = df["high"].values
    low = df["low"].values
    close = df["close"].values

    ind = indicators(df, atr_n, g_min, hold_bars, stop_atr)
    is_first = ind["is_first_of_day"].values
    gap = ind["gap"].values
    close_pos = ind["close_pos_in_range"].values
    prev_session_close = ind["prev_session_close"].values
    atr = ind["atr"].values

    day_vals = _session_id(df.index).values

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    signal_bar_idx = None  # índice de la barra de señal (primera barra de sesión) para una entrada pendiente/abierta
    in_position = False
    entry_i = None
    entry_day = None
    stop_level = None

    for i in range(n):
        # Gestión de una posición abierta: comprobar salidas en la barra actual (i)
        if in_position:
            bars_held = i - entry_i
            same_day = day_vals[i] == entry_day
            hit_stop = (not np.isnan(stop_level)) and (low[i] <= stop_level)
            hit_gap_close = (not np.isnan(prev_session_close[entry_i])) and (
                close[i] >= prev_session_close[entry_i]
            )
            time_exit = bars_held >= hold_bars
            end_of_session = (i + 1 >= n) or (day_vals[i + 1] != entry_day) or (not same_day)

            if hit_stop or hit_gap_close or time_exit or end_of_session or (not same_day):
                exits[i] = True
                in_position = False
                entry_i = None
                entry_day = None
                stop_level = None
                signal_bar_idx = None

        # Detección de señal en la barra i (primera barra de la sesión europea)
        if is_first[i]:
            valid = (
                not np.isnan(gap[i])
                and not np.isnan(close_pos[i])
                and not np.isnan(atr[i])
                and gap[i] <= -g_min
                and close_pos[i] >= (2.0 / 3.0)
            )
            if valid:
                signal_bar_idx = i
            else:
                signal_bar_idx = None

        # Entrada en la barra siguiente a la señal, si no hay posición abierta
        elif (
            signal_bar_idx is not None
            and not in_position
            and i == signal_bar_idx + 1
            and day_vals[i] == day_vals[signal_bar_idx]
        ):
            entries[i] = True
            in_position = True
            entry_i = i
            entry_day = day_vals[i]
            stop_level = low[signal_bar_idx] - stop_atr * atr[signal_bar_idx]
            signal_bar_idx = None

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s