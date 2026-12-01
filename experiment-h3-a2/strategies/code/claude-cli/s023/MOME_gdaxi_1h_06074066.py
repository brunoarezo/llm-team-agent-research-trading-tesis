import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_gap": (0.3, 2.5, "float"),
    "n_vol": (10, 80, "int"),
    "hold_bars": (2, 8, "int"),
}


def _session_open_mask(df):
    # Primera barra de cada día de calendario = reapertura tras la pausa nocturna.
    day = df.index.normalize()
    return day != day.to_series().shift(1).values


def indicators(df, umbral_gap, n_vol, hold_bars):
    close = df["close"]
    open_ = df["open"]

    log_close = np.log(close)
    log_open = np.log(open_)

    ret = log_close.diff()
    sigma_t = ret.rolling(window=n_vol, min_periods=n_vol).std()

    is_session_open = pd.Series(_session_open_mask(df), index=df.index)

    prev_close_log = log_close.shift(1)
    gap_t = log_open - prev_close_log
    gap_t = gap_t.where(is_session_open)

    gap_z = gap_t / sigma_t

    out = pd.DataFrame(index=df.index)
    out["gap_t"] = gap_t
    out["sigma_t"] = sigma_t
    out["gap_z"] = gap_z
    out["is_session_open"] = is_session_open
    out["bar_range_confirm"] = (close > open_)

    return out


def generate_signals(df, umbral_gap, n_vol, hold_bars):
    ind = indicators(df, umbral_gap, n_vol, hold_bars)

    close = df["close"]
    low = df["low"]
    open_ = df["open"]

    entries = (
        ind["is_session_open"]
        & (ind["gap_z"] > umbral_gap)
        & ind["bar_range_confirm"]
    ).fillna(False)

    n = len(df)
    entries_arr = entries.to_numpy()
    low_arr = low.to_numpy()
    close_arr = close.to_numpy()
    open_arr = open_.to_numpy()

    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    entry_bar_low = np.nan
    bars_in_trade = 0

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            time_exit = bars_in_trade >= hold_bars
            stop_exit = close_arr[i] < entry_bar_low
            if time_exit or stop_exit:
                exits_arr[i] = True
                in_position = False
                entry_idx = -1
                entry_bar_low = np.nan
                bars_in_trade = 0
                # Una sola entrada por día: no reabrir en la misma barra de salida.
                continue

        if not in_position and entries_arr[i]:
            in_position = True
            entry_idx = i
            entry_bar_low = low_arr[i]
            bars_in_trade = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits