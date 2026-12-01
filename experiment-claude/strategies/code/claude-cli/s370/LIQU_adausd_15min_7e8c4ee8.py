import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hour_start": (0, 20, "int"),
    "window_len": (2, 6, "int"),
    "drop_pct": (0.1, 2.0, "float"),
    "vol_lookback": (40, 150, "int"),
    "hold_bars": (4, 24, "int"),
}


def _session_open(df, hour_start, window_len):
    """Close del precio registrado al inicio de cada ventana diaria (primera
    barra cuya hora cae en [hour_start, hour_start+window_len)), propagado
    hacia adelante solo dentro de esa ventana, sin usar datos futuros."""
    hours = df.index.hour
    hour_end = (hour_start + window_len) % 24
    if hour_start < hour_end:
        in_window = (hours >= hour_start) & (hours < hour_end)
    else:
        # ventana que cruza medianoche
        in_window = (hours >= hour_start) | (hours < hour_end)

    day_key = df.index.date
    # identificador de "sesión": cambia cada vez que empieza una nueva ventana
    # (entra en in_window viniendo de False) o cuando cambia de día estando
    # fuera de ventana (para no arrastrar sesiones antiguas)
    session_id = np.where(in_window, pd.factorize(day_key)[0], -1)

    open_price = pd.Series(np.nan, index=df.index)
    current_session = None
    current_open = np.nan
    opens = np.empty(len(df))
    for i in range(len(df)):
        if in_window[i]:
            if session_id[i] != current_session:
                current_session = session_id[i]
                current_open = df["close"].iloc[i]
            opens[i] = current_open
        else:
            current_session = None
            current_open = np.nan
            opens[i] = np.nan
    open_price = pd.Series(opens, index=df.index)
    return in_window, open_price


def indicators(df, hour_start, window_len, drop_pct, vol_lookback, hold_bars):
    in_window, session_open = _session_open(df, hour_start, window_len)

    drop_from_open = (session_open - df["close"]) / session_open * 100.0

    vol_median = df["volume"].rolling(vol_lookback, min_periods=vol_lookback // 2).median()
    low_volume = df["volume"] < vol_median

    out = pd.DataFrame(index=df.index)
    out["in_window"] = in_window.astype(float)
    out["session_open"] = session_open
    out["drop_from_open_pct"] = drop_from_open
    out["vol_median"] = vol_median
    out["low_volume"] = low_volume.astype(float)
    return out


def generate_signals(df, hour_start, window_len, drop_pct, vol_lookback, hold_bars):
    ind = indicators(df, hour_start, window_len, drop_pct, vol_lookback, hold_bars)

    in_window = ind["in_window"] > 0
    drop_from_open = ind["drop_from_open_pct"]
    low_volume = ind["low_volume"] > 0
    session_open = ind["session_open"]

    raw_entry = in_window & (drop_from_open >= drop_pct) & low_volume

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    day_key = df.index.date
    already_entered_today = {}

    position_open = False
    entry_idx = -1
    entry_day = None

    for i in range(n):
        today = day_key[i]

        if position_open:
            bars_held = i - entry_idx
            recovered = df["close"].iloc[i] >= session_open.iloc[i] if not np.isnan(session_open.iloc[i]) else False
            window_closed = not in_window.iloc[i]
            if bars_held >= hold_bars or recovered or window_closed:
                exits.iloc[i] = True
                position_open = False
            continue

        if raw_entry.iloc[i] and already_entered_today.get(today, False) is False:
            entries.iloc[i] = True
            position_open = True
            entry_idx = i
            entry_day = today
            already_entered_today[today] = True

    return entries, exits