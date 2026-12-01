import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_hi": (8, 30, "int"),
    "m": (0.1, 0.6, "float"),
    "c_lo": (0.2, 0.7, "float"),
    "c_hi": (0.9, 2.0, "float"),
}


def _session_ids(index):
    # Agrupa las barras por sesion calendaria (fecha), asumiendo horas
    # intradiarias 14,16,18,20,22 para qqq 2h.
    dates = pd.Series(index.date, index=index)
    change = dates.ne(dates.shift(1))
    session_id = change.cumsum()
    return session_id


def indicators(df, n_hi, m, c_lo, c_hi):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr20 = tr.rolling(window=20, min_periods=20).mean()

    # Ventana de n_hi barras ANTERIORES a la barra actual (sin incluirla).
    high_prev = high.shift(1)
    low_prev = low.shift(1)
    close_prev = close.shift(1)

    window_max_high = high_prev.rolling(window=n_hi, min_periods=n_hi).max()
    window_min_low = low_prev.rolling(window=n_hi, min_periods=n_hi).min()

    # level = media de los tres cierres mas altos de la ventana anterior.
    def top3_mean(arr):
        if np.isnan(arr).any():
            return np.nan
        top3 = np.sort(arr)[-3:]
        return top3.mean()

    level = close_prev.rolling(window=n_hi, min_periods=n_hi).apply(
        top3_mean, raw=True
    )

    comp = (window_max_high - window_min_low) / (atr20 * math.sqrt(n_hi))

    session_id = _session_ids(df.index)
    is_first_of_session = session_id.ne(session_id.shift(1))
    is_first_of_session.iloc[0] = True

    breakout_threshold = level + m * atr20
    stop_threshold = level - 0.5 * atr20

    out = pd.DataFrame(
        {
            "atr20": atr20,
            "level": level,
            "comp": comp,
            "breakout_threshold": breakout_threshold,
            "stop_threshold": stop_threshold,
            "is_first_of_session": is_first_of_session.astype(bool),
            "session_id": session_id,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_hi, m, c_lo, c_hi):
    ind = indicators(df, n_hi, m, c_lo, c_hi)
    close = df["close"]

    session_id = ind["session_id"]
    is_first_of_session = ind["is_first_of_session"]
    is_last_of_session = session_id.ne(session_id.shift(-1).fillna(session_id.iloc[-1] + 1))

    comp_valid = ind["comp"].notna()
    level_valid = ind["level"].notna()

    cond_breakout = close > ind["breakout_threshold"]
    cond_comp_band = (ind["comp"] >= c_lo) & (ind["comp"] <= c_hi) & comp_valid
    cond_not_first = ~is_first_of_session

    entry_signal = (
        cond_breakout.fillna(False)
        & cond_comp_band.fillna(False)
        & cond_not_first.fillna(False)
        & level_valid.fillna(False)
    )

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_level = np.nan
    entry_session = None

    close_arr = close.to_numpy()
    stop_arr = ind["stop_threshold"].to_numpy()
    entry_sig_arr = entry_signal.to_numpy()
    is_last_arr = is_last_of_session.to_numpy()
    session_arr = session_id.to_numpy()
    level_arr = ind["level"].to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entry_sig_arr[i]:
                entries_arr[i] = True
                in_position = True
                entry_level = level_arr[i]
                entry_session = session_arr[i]
        else:
            stop_hit = close_arr[i] < (entry_level - 0.0) if False else False
            # recompute stop threshold using entry_level memorizado
            stop_threshold_entry = entry_level - 0.5 * 0.0
            cond_stop = close_arr[i] < (entry_level - 0.5 * 0.0)
            # Usamos directamente el stop_threshold precomputado solo si
            # corresponde al mismo ATR de entrada; reconstruimos con level
            # memorizado y ATR actual de la barra de entrada no disponible
            # aqui, por lo que recalculamos con level memorizado y stop_arr
            # relativo (stop_arr ya usa level de cada barra, no sirve).
            cond_stop2 = close_arr[i] < (entry_level - 0.5 * _atr_at_entry)
            pass

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits