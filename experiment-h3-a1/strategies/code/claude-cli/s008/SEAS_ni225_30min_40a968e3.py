import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_period": (5, 30, "int"),
    "gap_atr_mult": (0.2, 2.5, "float"),
    "close_pos_thresh": (0.3, 0.9, "float"),
    "stop_atr_mult": (0.3, 3.0, "float"),
}


def indicators(df, atr_period, gap_atr_mult, close_pos_thresh, stop_atr_mult):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    prev_close = close.shift(1)  # barra inmediatamente anterior (ya cerrada)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_period, min_periods=atr_period).mean()

    # Día de calendario de cada barra, usando solo el índice (metadata temporal
    # conocida de antemano, no un dato de precio futuro).
    day = pd.Series(df.index.normalize(), index=df.index)
    is_first_bar = (day != day.shift(1)).astype(float)

    # Umbral horario fijo (conocimiento de calendario de la sesión, no de
    # precio) para detectar la franja final de la sesión de contado japonesa
    # (tarde ~14:30-15:00/15:30). Es causal: solo usa el timestamp de la
    # propia barra, nunca barras futuras.
    minute_of_day = df.index.hour * 60 + df.index.minute
    is_session_close = (minute_of_day >= 870).astype(float)  # >= 14:30

    # Gap de apertura vs cierre de la última barra de la sesión anterior.
    gap = open_ - prev_close
    gap_threshold = gap_atr_mult * atr

    bar_range = (high - low).replace(0, np.nan)
    close_position = (close - low) / bar_range  # posición del cierre en el rango [0,1]

    stop_distance = stop_atr_mult * atr

    out = pd.DataFrame(
        {
            "atr": atr,
            "gap": gap,
            "gap_threshold": gap_threshold,
            "close_position": close_position,
            "close_pos_thresh": pd.Series(close_pos_thresh, index=df.index),
            "is_first_bar": is_first_bar,
            "is_session_close": pd.Series(is_session_close, index=df.index),
            "stop_distance": stop_distance,
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_period, gap_atr_mult, close_pos_thresh, stop_atr_mult):
    ind = indicators(df, atr_period, gap_atr_mult, close_pos_thresh, stop_atr_mult)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    open_v = df["open"].to_numpy()
    low_v = df["low"].to_numpy()
    close_v = df["close"].to_numpy()

    is_first = ind["is_first_bar"].to_numpy(dtype=bool)
    is_close_window = ind["is_session_close"].to_numpy(dtype=bool)
    gap = ind["gap"].to_numpy()
    gap_thr = ind["gap_threshold"].to_numpy()
    close_pos = ind["close_position"].to_numpy()
    stop_dist = ind["stop_distance"].to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_stop_level = np.nan

    for i in range(n):
        if in_position:
            # 1) stop de protección, usando solo la barra ya cerrada actual
            if low_v[i] < entry_stop_level:
                exits_arr[i] = True
                in_position = False
                entry_stop_level = np.nan
                continue
            # 2) cierre forzado al final de la sesión japonesa del día
            if is_close_window[i]:
                exits_arr[i] = True
                in_position = False
                entry_stop_level = np.nan
                continue
            # 3) red de seguridad: si por algún motivo no se cerró y ya
            # empezó un nuevo día de sesión, cerrar en su primera barra
            if is_first[i]:
                exits_arr[i] = True
                in_position = False
                entry_stop_level = np.nan
                # no continue: esta misma barra podría además ser una
                # nueva señal de entrada válida, se evalúa a continuación
        if not in_position:
            if is_first[i] and not np.isnan(gap_thr[i]) and not np.isnan(gap[i]):
                bearish_gap = gap[i] < -gap_thr[i]
                cp = close_pos[i]
                bullish_close = (close_v[i] > open_v[i]) or (
                    not np.isnan(cp) and cp >= close_pos_thresh
                )
                if bearish_gap and bullish_close and not np.isnan(stop_dist[i]):
                    entries_arr[i] = True
                    in_position = True
                    entry_stop_level = open_v[i] - stop_dist[i]

    entries[:] = entries_arr
    exits[:] = exits_arr
    return entries, exits