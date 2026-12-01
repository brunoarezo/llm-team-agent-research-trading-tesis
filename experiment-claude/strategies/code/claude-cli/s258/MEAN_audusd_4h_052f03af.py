import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_barras": (5, 60, "int"),
    "close_pos_thresh": (0.50, 0.90, "float"),
    "atr_period": (5, 30, "int"),
    "atr_median_window": (40, 160, "int"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, n_barras, close_pos_thresh, atr_period, atr_median_window, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_period, min_periods=atr_period).mean()
    atr_median = atr.rolling(atr_median_window, min_periods=atr_median_window).median()

    # minimo de los N_barras anteriores, excluyendo la barra actual
    min_low_prev = low.shift(1).rolling(n_barras, min_periods=n_barras).min()

    bar_range = high - low
    close_pos = (close - low) / bar_range.replace(0, np.nan)

    m = max(1, n_barras // 2)
    # maximo de las ultimas N_barras/2 barras previas, excluyendo la actual
    target_level = high.shift(1).rolling(m, min_periods=m).max()

    out = pd.DataFrame(index=df.index)
    out["min_low_prev"] = min_low_prev
    out["close_pos"] = close_pos
    out["atr"] = atr
    out["atr_median"] = atr_median
    out["target_level"] = target_level
    return out


def generate_signals(df, n_barras, close_pos_thresh, atr_period, atr_median_window, hold_max):
    ind = indicators(df, n_barras, close_pos_thresh, atr_period, atr_median_window, hold_max)

    low = df["low"]
    close = df["close"]

    sweep = low < ind["min_low_prev"]
    recovered = close > ind["min_low_prev"]
    close_high_third = ind["close_pos"] > close_pos_thresh
    vol_ok = ind["atr"] > ind["atr_median"]

    entry_signal = (sweep & recovered & close_high_third & vol_ok).fillna(False).to_numpy()

    low_arr = low.to_numpy()
    close_arr = close.to_numpy()
    target_arr = ind["target_level"].to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_low = np.nan
    bars_since_entry = 0

    for i in range(n):
        if in_position:
            bars_since_entry += 1
            tgt = target_arr[i]
            hit_target = (not np.isnan(tgt)) and close_arr[i] > tgt
            hit_stop = close_arr[i] < entry_low
            hit_time = bars_since_entry >= hold_max
            if hit_target or hit_stop or hit_time:
                exits[i] = True
                in_position = False
        else:
            if entry_signal[i]:
                entries[i] = True
                in_position = True
                entry_low = low_arr[i]
                bars_since_entry = 0

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s