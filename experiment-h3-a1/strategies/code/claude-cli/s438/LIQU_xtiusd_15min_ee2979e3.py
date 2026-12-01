import pandas as pd
import numpy as np

PARAM_SPACE = {
    "window_start_hour": (15, 21, "int"),
    "pressure_threshold_pct": (0.3, 2.0, "float"),
    "hold_bars": (1, 10, "int"),
    "norm_lookback": (10, 100, "int"),
}


def indicators(df, window_start_hour, pressure_threshold_pct, hold_bars, norm_lookback):
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    ret = close.pct_change()
    vol_std = ret.rolling(norm_lookback, min_periods=norm_lookback).std()

    hours = df.index.hour.values
    days = df.index.normalize().values
    n = len(df)
    window_end_hour = window_start_hour + 2

    in_window = (hours >= window_start_hour) & (hours < window_end_hour)

    vols = volume.values
    opens = open_.values
    rets = ret.values

    # Running (causal) best volume bar within the current day's window:
    # updated bar by bar using only data available up to and including bar i.
    best_vol = np.full(n, -np.inf)
    best_open = np.full(n, np.nan)
    best_ret = np.full(n, np.nan)

    cur_best_vol = -np.inf
    cur_best_open = np.nan
    cur_best_ret = np.nan
    cur_day = None

    for i in range(n):
        if days[i] != cur_day:
            cur_day = days[i]
            cur_best_vol = -np.inf
            cur_best_open = np.nan
            cur_best_ret = np.nan
        if in_window[i] and vols[i] > cur_best_vol:
            cur_best_vol = vols[i]
            cur_best_open = opens[i]
            cur_best_ret = rets[i]
        best_vol[i] = cur_best_vol
        best_open[i] = cur_best_open
        best_ret[i] = cur_best_ret

    # A bar is flagged as "window just closed" purely from its own timestamp
    # (known at bar open) and the previous (already closed) bar's timestamp.
    window_closed_now = np.zeros(n, dtype=bool)
    for i in range(1, n):
        if days[i] == days[i - 1] and in_window[i - 1] and not in_window[i]:
            window_closed_now[i] = True

    # The settlement bar's open/return are only "finalized" once the window has
    # fully closed, i.e. using the PREVIOUS bar's running-best value (strictly
    # past data), attributed to the bar where the window-closed flag fires.
    settlement_ret = np.full(n, np.nan)
    settlement_open = np.full(n, np.nan)
    for i in range(1, n):
        if window_closed_now[i]:
            settlement_ret[i] = best_ret[i - 1]
            settlement_open[i] = best_open[i - 1]

    vol_std_vals = vol_std.values
    pressure_z = np.full(n, np.nan)
    valid = (~np.isnan(settlement_ret)) & (~np.isnan(vol_std_vals)) & (vol_std_vals > 0)
    pressure_z[valid] = settlement_ret[valid] / vol_std_vals[valid]

    out = pd.DataFrame(
        {
            "vol_std": vol_std_vals,
            "in_window": in_window.astype(float),
            "window_closed_now": window_closed_now.astype(float),
            "settlement_ret": settlement_ret,
            "settlement_open": settlement_open,
            "pressure_z": pressure_z,
        },
        index=df.index,
    )
    return out


def generate_signals(df, window_start_hour, pressure_threshold_pct, hold_bars, norm_lookback):
    ind = indicators(df, window_start_hour, pressure_threshold_pct, hold_bars, norm_lookback)
    n = len(df)

    window_closed_now = ind["window_closed_now"].values > 0.5
    pressure_z = ind["pressure_z"].values
    settlement_open_vals = ind["settlement_open"].values

    cond = window_closed_now & (~np.isnan(pressure_z)) & (pressure_z < -pressure_threshold_pct)

    entries = np.zeros(n, dtype=bool)
    entries[cond] = True

    exits = np.zeros(n, dtype=bool)
    close = df["close"].values

    in_position = False
    entry_idx = -1
    entry_settlement_open = np.nan

    for i in range(n):
        if not in_position and entries[i]:
            in_position = True
            entry_idx = i
            entry_settlement_open = settlement_open_vals[i]
            continue
        if in_position:
            bars_held = i - entry_idx
            recovered = (not np.isnan(entry_settlement_open)) and close[i] >= entry_settlement_open
            if bars_held >= hold_bars or recovered:
                exits[i] = True
                in_position = False
                entry_idx = -1
                entry_settlement_open = np.nan

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s