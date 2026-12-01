import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_eff": (5, 35, "int"),
    "eff_min": (0.2, 0.7, "float"),
    "give_atr": (1.0, 3.5, "float"),
    "cool_bars": (0, 15, "int"),
    "atr_len": (10, 30, "int"),
}


def indicators(df, n_eff, eff_min, give_atr, cool_bars, atr_len):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    close_shift_n = close.shift(n_eff)
    net_change = (close - close_shift_n).abs()

    abs_diff = close.diff().abs()
    path_sum = abs_diff.rolling(window=n_eff, min_periods=n_eff).sum()

    efficiency_ratio = net_change / path_sum.replace(0.0, np.nan)
    efficiency_ratio = efficiency_ratio.fillna(0.0)

    direction_up = close > close_shift_n

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(window=atr_len, min_periods=atr_len).mean()

    out = pd.DataFrame(index=df.index)
    out["efficiency_ratio"] = efficiency_ratio
    out["direction_up"] = direction_up.astype(float)
    out["atr"] = atr
    out["net_change"] = net_change
    out["path_sum"] = path_sum
    return out


def generate_signals(df, n_eff, eff_min, give_atr, cool_bars, atr_len):
    close = df["close"]
    ind = indicators(df, n_eff, eff_min, give_atr, cool_bars, atr_len)

    efficiency_ratio = ind["efficiency_ratio"]
    direction_up = ind["direction_up"] > 0.5
    atr = ind["atr"]

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    eff_vals = efficiency_ratio.to_numpy()
    dir_vals = direction_up.to_numpy()
    atr_vals = atr.to_numpy()
    close_vals = close.to_numpy()

    in_position = False
    entry_idx = -1
    running_max_close = -np.inf
    last_exit_idx = -10**9

    for i in range(n):
        if not in_position:
            if np.isnan(eff_vals[i]) or np.isnan(atr_vals[i]):
                continue
            bars_since_exit = i - last_exit_idx
            if (
                eff_vals[i] > eff_min
                and dir_vals[i]
                and bars_since_exit > cool_bars
            ):
                entries[i] = True
                in_position = True
                entry_idx = i
                running_max_close = close_vals[i]
        else:
            running_max_close = max(running_max_close, close_vals[i])

            giveback_exit = False
            if not np.isnan(atr_vals[i]):
                threshold = running_max_close - give_atr * atr_vals[i]
                if close_vals[i] < threshold:
                    giveback_exit = True

            reversal_exit = False
            if not np.isnan(eff_vals[i]):
                if eff_vals[i] < (eff_min / 2.0) and not dir_vals[i]:
                    reversal_exit = True

            if i > entry_idx and (giveback_exit or reversal_exit):
                exits[i] = True
                in_position = False
                last_exit_idx = i
                running_max_close = -np.inf

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s