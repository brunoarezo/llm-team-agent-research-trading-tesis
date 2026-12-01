import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_period": (10, 30, "int"),
    "expansion_mult": (1.5, 4.0, "float"),
    "close_pos_thresh": (0.2, 0.5, "float"),
    "max_hold_bars": (10, 40, "int"),
    "stop_atr_mult": (0.2, 1.5, "float"),
}


def indicators(df, atr_period, expansion_mult, close_pos_thresh, max_hold_bars, stop_atr_mult):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)

    atr = tr.rolling(window=atr_period, min_periods=atr_period).mean()

    true_range = tr
    prev_true_range = true_range.shift(1)
    prev_atr = atr.shift(1)

    # posición del cierre dentro del rango de la barra previa (0 = mínimo, 1 = máximo)
    prev_high = high.shift(1)
    prev_low = low.shift(1)
    prev_range = (prev_high - prev_low).replace(0, np.nan)
    prev_close_pos = (prev_close - prev_low) / prev_range

    expansion_ratio = prev_true_range / prev_atr

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["true_range"] = true_range
    out["prev_true_range"] = prev_true_range
    out["prev_atr"] = prev_atr
    out["expansion_ratio"] = expansion_ratio
    out["prev_close_pos"] = prev_close_pos
    out["prev_low"] = prev_low
    out["prev_high"] = prev_high
    out["low"] = low
    out["close"] = close
    return out


def generate_signals(df, atr_period, expansion_mult, close_pos_thresh, max_hold_bars, stop_atr_mult):
    ind = indicators(df, atr_period, expansion_mult, close_pos_thresh, max_hold_bars, stop_atr_mult)

    high = df["high"]
    low = df["low"]
    close = df["close"]

    expansion_bar = (
        (ind["expansion_ratio"] > expansion_mult)
        & (ind["prev_close_pos"] < close_pos_thresh)
    )

    no_new_low = low >= ind["prev_low"]

    entries = (expansion_bar & no_new_low).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    exp_high = np.full(n, np.nan)
    exp_low = np.full(n, np.nan)
    exp_atr = np.full(n, np.nan)

    prev_high_arr = ind["prev_high"].to_numpy()
    prev_low_arr = ind["prev_low"].to_numpy()
    prev_atr_arr = ind["prev_atr"].to_numpy()
    close_arr = close.to_numpy()
    low_arr = low.to_numpy()
    entries_arr = entries.to_numpy()

    in_position = False
    bars_in_pos = 0
    cur_exp_high = np.nan
    cur_exp_low = np.nan
    cur_exp_atr = np.nan

    exits_arr = np.full(n, False)

    for i in range(n):
        if in_position:
            bars_in_pos += 1
            stop_level = cur_exp_low - stop_atr_mult * cur_exp_atr
            hit_target = close_arr[i] > cur_exp_high
            hit_stop = close_arr[i] < stop_level
            hit_time = bars_in_pos >= max_hold_bars

            if hit_target or hit_stop or hit_time:
                exits_arr[i] = True
                in_position = False
                bars_in_pos = 0
                cur_exp_high = np.nan
                cur_exp_low = np.nan
                cur_exp_atr = np.nan
            continue

        if entries_arr[i]:
            in_position = True
            bars_in_pos = 0
            cur_exp_high = prev_high_arr[i]
            cur_exp_low = prev_low_arr[i]
            cur_exp_atr = prev_atr_arr[i]

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits