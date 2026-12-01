import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_barras": (2, 10, "int"),
    "caida_atr": (1.0, 3.5, "float"),
    "act_ratio": (0.5, 1.3, "float"),
    "hold_max": (6, 30, "int"),
    "stop_atr": (1.5, 3.5, "float"),
}


def indicators(df, n_barras, caida_atr, act_ratio, hold_max, stop_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=20, min_periods=20).mean()

    ret_n = close / close.shift(n_barras) - 1.0

    vol_sum_n = volume.rolling(window=n_barras, min_periods=n_barras).sum()
    vol_mean_96 = volume.rolling(window=96, min_periods=96).mean()
    vol_avg_n_expected = vol_mean_96 * n_barras

    act_fraction = vol_sum_n / vol_avg_n_expected

    atr_move = atr.replace(0, np.nan)
    drop_in_atr = (close - close.shift(n_barras)) / atr_move

    bounce = close - low

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["ret_n"] = ret_n
    out["vol_sum_n"] = vol_sum_n
    out["vol_mean_96"] = vol_mean_96
    out["act_fraction"] = act_fraction
    out["drop_in_atr"] = drop_in_atr
    out["bounce"] = bounce
    out["close_n_ago"] = close.shift(n_barras)
    return out


def generate_signals(df, n_barras, caida_atr, act_ratio, hold_max, stop_atr):
    close = df["close"]
    low = df["low"]

    ind = indicators(df, n_barras, caida_atr, act_ratio, hold_max, stop_atr)

    drop_in_atr = ind["drop_in_atr"]
    act_fraction = ind["act_fraction"]
    close_n_ago = ind["close_n_ago"]

    cond_caida = drop_in_atr < -caida_atr
    cond_actividad = act_fraction < act_ratio
    cond_rebote = close > low

    entries = (cond_caida & cond_actividad & cond_rebote).fillna(False)

    n = len(df)
    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    close_n_ago_arr = close_n_ago.to_numpy()
    low_arr = low.to_numpy()
    atr_arr = ind["atr"].to_numpy()

    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    stop_level = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            target_level = close_n_ago_arr[entry_idx]

            hit_recovery = (
                not math.isnan(target_level) and close_arr[i] >= target_level
            )
            hit_time = bars_held >= hold_max
            hit_stop = (not math.isnan(stop_level)) and (low_arr[i] <= stop_level)

            if hit_recovery or hit_time or hit_stop:
                exits_arr[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
                stop_level = np.nan
                continue

        if (not in_position) and entries_arr[i]:
            in_position = True
            entry_idx = i
            entry_price = close_arr[i]
            atr_val = atr_arr[i]
            if not math.isnan(atr_val):
                stop_level = entry_price - stop_atr * atr_val
            else:
                stop_level = np.nan

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits