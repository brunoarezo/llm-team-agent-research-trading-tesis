import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vwap_window": (10, 90, "int"),
    "slope_bars": (3, 12, "int"),
    "exit_buffer": (0.0, 0.01, "float"),
    "max_hold": (10, 60, "int"),
}


def indicators(df, vwap_window, slope_bars, exit_buffer, max_hold):
    close = df["close"]
    volume = df["volume"]

    pv = close * volume
    sum_pv = pv.rolling(window=vwap_window, min_periods=vwap_window).sum()
    sum_vol = volume.rolling(window=vwap_window, min_periods=vwap_window).sum()
    rolling_vwap = sum_pv / sum_vol

    vwap_shifted = rolling_vwap.shift(slope_bars)
    vwap_slope_up = rolling_vwap > vwap_shifted

    exit_threshold = rolling_vwap * (1.0 - exit_buffer)

    out = pd.DataFrame(index=df.index)
    out["rolling_vwap"] = rolling_vwap
    out["vwap_shifted"] = vwap_shifted
    out["vwap_slope_up"] = vwap_slope_up
    out["exit_threshold"] = exit_threshold
    out["close"] = close
    return out


def generate_signals(df, vwap_window, slope_bars, exit_buffer, max_hold):
    ind = indicators(df, vwap_window, slope_bars, exit_buffer, max_hold)

    close = df["close"]
    rolling_vwap = ind["rolling_vwap"]
    vwap_slope_up = ind["vwap_slope_up"]
    exit_threshold = ind["exit_threshold"]

    valid = rolling_vwap.notna() & exit_threshold.notna()

    entry_cond = valid & (close > rolling_vwap) & vwap_slope_up

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    close_vals = close.values
    vwap_vals = rolling_vwap.values
    exit_thr_vals = exit_threshold.values
    slope_up_vals = vwap_slope_up.values
    valid_vals = valid.values
    entry_cond_vals = entry_cond.values

    for i in range(n):
        if not in_position:
            if entry_cond_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            do_exit = False

            if valid_vals[i]:
                if close_vals[i] < exit_thr_vals[i]:
                    do_exit = True
                elif not slope_up_vals[i]:
                    do_exit = True

            if bars_held >= max_hold:
                do_exit = True

            if do_exit:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0

    return entries, exits