import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_regimen": (10, 100, "int"),
    "pos_min": (0.5, 0.9, "float"),
    "hora_apertura": (12, 15, "int"),
    "hora_cierre": (19, 22, "int"),
    "max_hold_bars": (4, 16, "int"),
}


def _session_bounds(df, hora_apertura, hora_cierre):
    hours = df.index.hour
    is_open_bar = hours == hora_apertura
    is_close_bar = hours == hora_cierre
    session_id = is_open_bar.astype(int).cumsum()
    return is_open_bar, is_close_bar, session_id


def indicators(df, n_regimen, pos_min, hora_apertura, hora_cierre, max_hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_regimen = close.rolling(window=n_regimen, min_periods=n_regimen).mean()

    is_open_bar, is_close_bar, session_id = _session_bounds(df, hora_apertura, hora_cierre)

    session_high = high.groupby(session_id).cummax()
    session_low = low.groupby(session_id).cummin()
    session_range = session_high - session_low
    close_pos = (close - session_low) / session_range.replace(0.0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["sma_regimen"] = sma_regimen
    out["session_high"] = session_high
    out["session_low"] = session_low
    out["session_range"] = session_range
    out["close_pos"] = close_pos
    out["is_open_bar"] = is_open_bar
    out["is_close_bar"] = is_close_bar
    out["session_id"] = session_id
    return out


def generate_signals(df, n_regimen, pos_min, hora_apertura, hora_cierre, max_hold_bars):
    ind = indicators(df, n_regimen, pos_min, hora_apertura, hora_cierre, max_hold_bars)

    close = df["close"]
    n = len(df)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    regime_up = close > ind["sma_regimen"]
    close_pos_ok = ind["close_pos"] > pos_min
    valid_range = ind["session_range"] > 0

    entry_condition = (
        ind["is_close_bar"]
        & regime_up
        & close_pos_ok
        & valid_range
        & ind["sma_regimen"].notna()
    )

    is_open_bar = ind["is_open_bar"].to_numpy()
    entry_cond_arr = entry_condition.to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_since_entry = 0
    entry_idx = -1

    for i in range(n):
        if in_position:
            bars_since_entry += 1
            hit_open = is_open_bar[i] and i > entry_idx
            forced = bars_since_entry >= max_hold_bars
            if hit_open or forced:
                exits_arr[i] = True
                in_position = False
                bars_since_entry = 0
                entry_idx = -1
                continue

        if not in_position and entry_cond_arr[i]:
            entries_arr[i] = True
            in_position = True
            bars_since_entry = 0
            entry_idx = i

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits