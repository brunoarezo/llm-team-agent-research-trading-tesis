import pandas as pd
import numpy as np

PARAM_SPACE = {
    "range_win": (5, 40, "int"),
    "range_mult": (1.1, 2.5, "float"),
    "ma_win": (10, 60, "int"),
    "close_pos_thr": (0.15, 0.45, "float"),
    "hold_bars": (5, 60, "int"),
}


def indicators(df, range_win, range_mult, ma_win, close_pos_thr, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    true_range = high - low
    avg_range = true_range.rolling(range_win, min_periods=range_win).mean()
    range_ratio = true_range / avg_range

    denom = (high - low).replace(0.0, np.nan)
    close_pos = (close - low) / denom
    close_pos = close_pos.fillna(0.5)

    ma = close.rolling(ma_win, min_periods=ma_win).mean()

    out = pd.DataFrame(index=df.index)
    out["true_range"] = true_range
    out["avg_range"] = avg_range
    out["range_ratio"] = range_ratio
    out["close_pos"] = close_pos
    out["ma"] = ma
    out["close_below_ma"] = close < ma
    return out


def generate_signals(df, range_win, range_mult, ma_win, close_pos_thr, hold_bars):
    ind = indicators(df, range_win, range_mult, ma_win, close_pos_thr, hold_bars)

    close = df["close"]

    expansion = ind["range_ratio"] > range_mult
    low_close = ind["close_pos"] < close_pos_thr
    below_ma = close < ind["ma"]

    valid = ind["range_ratio"].notna() & ind["ma"].notna()

    entries = expansion & low_close & below_ma & valid
    entries = entries.fillna(False)

    back_above_ma = close >= ind["ma"]
    range_normalized = ind["true_range"] < ind["avg_range"]

    n = len(df)
    entries_arr = entries.to_numpy()
    back_above_ma_arr = back_above_ma.to_numpy()
    range_normalized_arr = range_normalized.to_numpy()
    valid_arr = ind["avg_range"].notna().to_numpy()

    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_trade = 0

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            exit_signal = back_above_ma_arr[i] or (valid_arr[i] and range_normalized_arr[i]) or (bars_in_trade >= hold_bars)
            if exit_signal:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0
        else:
            if entries_arr[i]:
                in_position = True
                bars_in_trade = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits