import pandas as pd
import numpy as np

PARAM_SPACE = {
    "er_len": (10, 80, "int"),
    "er_min": (0.20, 0.60, "float"),
    "er_exit": (0.08, 0.30, "float"),
    "ma_len": (100, 500, "int"),
    "max_hold": (40, 250, "int"),
}


def _efficiency_ratio(close, er_len):
    net_change = (close - close.shift(er_len)).abs()
    path_sum = close.diff().abs().rolling(er_len).sum()
    er = net_change / path_sum.replace(0, np.nan)
    return er


def indicators(df, er_len, er_min, er_exit, ma_len, max_hold):
    close = df["close"]

    er = _efficiency_ratio(close, er_len)
    sma = close.rolling(ma_len).mean()
    direction_up = close > close.shift(er_len)

    out = pd.DataFrame(index=df.index)
    out["er"] = er
    out["sma"] = sma
    out["direction_up"] = direction_up.astype(float)
    out["close_gt_sma"] = (close > sma).astype(float)
    return out


def generate_signals(df, er_len, er_min, er_exit, ma_len, max_hold):
    close = df["close"]

    er = _efficiency_ratio(close, er_len)
    sma = close.rolling(ma_len).mean()
    direction_up = close > close.shift(er_len)
    above_sma = close > sma

    # Señales calculadas con info hasta la barra actual (close); el motor de
    # backtest se encarga de ejecutar en la apertura siguiente.
    raw_entry = above_sma & direction_up & (er >= er_min)
    raw_exit_signal = (er < er_exit) | (~above_sma)

    valid = er.notna() & sma.notna()
    raw_entry = raw_entry & valid

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_pos = 0

    entry_vals = raw_entry.to_numpy()
    exit_sig_vals = raw_exit_signal.to_numpy()
    entries_arr = entries.to_numpy().copy()
    exits_arr = exits.to_numpy().copy()

    for i in range(n):
        if not in_position:
            if entry_vals[i]:
                entries_arr[i] = True
                in_position = True
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            if exit_sig_vals[i] or bars_in_pos >= max_hold:
                exits_arr[i] = True
                in_position = False
                bars_in_pos = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits