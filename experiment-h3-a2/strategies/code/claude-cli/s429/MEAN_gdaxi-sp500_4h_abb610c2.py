import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (2, 12, "int"),
    "std_window": (40, 300, "int"),
    "entry_k": (0.8, 3.0, "float"),
    "exit_k": (0.0, 1.0, "float"),
    "max_hold": (4, 30, "int"),
}


def indicators(df_a, df_b, lookback, std_window, entry_k, exit_k, max_hold):
    close_a = df_a["close"]
    close_b = df_b["close"]

    ret_a = close_a / close_a.shift(lookback) - 1.0
    ret_b = close_b / close_b.shift(lookback) - 1.0

    rel = ret_a - ret_b
    std = rel.rolling(std_window).std()

    upper_entry = entry_k * std
    lower_entry = -entry_k * std
    upper_exit = exit_k * std
    lower_exit = -exit_k * std

    out = pd.DataFrame(index=df_a.index)
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["rel"] = rel
    out["std"] = std
    out["upper_entry"] = upper_entry
    out["lower_entry"] = lower_entry
    out["upper_exit"] = upper_exit
    out["lower_exit"] = lower_exit

    return out


def generate_signals(df_a, df_b, lookback, std_window, entry_k, exit_k, max_hold):
    ind = indicators(df_a, df_b, lookback, std_window, entry_k, exit_k, max_hold)

    rel = ind["rel"]
    std = ind["std"]
    ret_b = ind["ret_b"]

    valid = rel.notna() & std.notna() & (std > 0)

    cheap_spread = valid & (rel < -entry_k * std) & (ret_b > 0)
    expensive_spread = valid & (rel > entry_k * std) & (ret_b < 0)

    entries_long = cheap_spread
    entries_short = expensive_spread

    converge = valid & (rel.abs() < exit_k * std)

    n = len(rel)
    exits_long = pd.Series(False, index=rel.index)
    exits_short = pd.Series(False, index=rel.index)

    in_long = False
    in_short = False
    bars_in_pos = 0

    idx = rel.index
    entries_long_arr = entries_long.to_numpy()
    entries_short_arr = entries_short.to_numpy()
    converge_arr = converge.to_numpy()

    exits_long_arr = np.zeros(n, dtype=bool)
    exits_short_arr = np.zeros(n, dtype=bool)
    final_entries_long = np.zeros(n, dtype=bool)
    final_entries_short = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_long:
            bars_in_pos += 1
            if converge_arr[i] or bars_in_pos >= max_hold:
                exits_long_arr[i] = True
                in_long = False
                bars_in_pos = 0
        elif in_short:
            bars_in_pos += 1
            if converge_arr[i] or bars_in_pos >= max_hold:
                exits_short_arr[i] = True
                in_short = False
                bars_in_pos = 0

        if not in_long and not in_short:
            if entries_long_arr[i]:
                final_entries_long[i] = True
                in_long = True
                bars_in_pos = 0
            elif entries_short_arr[i]:
                final_entries_short[i] = True
                in_short = True
                bars_in_pos = 0

    entries_long_final = pd.Series(final_entries_long, index=idx)
    entries_short_final = pd.Series(final_entries_short, index=idx)
    exits_long_final = pd.Series(exits_long_arr, index=idx)
    exits_short_final = pd.Series(exits_short_arr, index=idx)

    return entries_long_final, exits_long_final, entries_short_final, exits_short_final