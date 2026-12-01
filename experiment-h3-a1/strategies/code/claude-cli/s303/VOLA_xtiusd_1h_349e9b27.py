import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_corto": (4, 15, "int"),
    "vol_largo": (30, 90, "int"),
    "comp_k": (0.4, 0.9, "float"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, vol_corto, vol_largo, comp_k, hold_max):
    returns = df["close"].pct_change()

    std_corto = returns.rolling(vol_corto).std()
    std_largo = returns.rolling(vol_largo).std()

    vol_ratio = std_corto / std_largo

    tick_median = df["volume"].rolling(vol_largo).median()

    out = pd.DataFrame(index=df.index)
    out["vol_ratio"] = vol_ratio
    out["vol_ratio_prev"] = vol_ratio.shift(1)
    out["tick_median"] = tick_median
    out["comp_threshold"] = comp_k
    return out


def generate_signals(df, vol_corto, vol_largo, comp_k, hold_max):
    ind = indicators(df, vol_corto, vol_largo, comp_k, hold_max)

    vol_ratio = ind["vol_ratio"]
    vol_ratio_prev = ind["vol_ratio_prev"]
    tick_median = ind["tick_median"]

    was_compressed = vol_ratio_prev < comp_k
    now_expanded = vol_ratio >= comp_k
    close_up = df["close"] > df["close"].shift(1)
    tick_confirm = df["volume"] > tick_median

    entries = was_compressed & now_expanded & close_up & tick_confirm
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    entry_arr = entries.to_numpy()
    ratio_arr = vol_ratio.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            ratio_below = (not np.isnan(ratio_arr[i])) and (ratio_arr[i] < comp_k)
            if ratio_below or bars_in_trade >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0
                continue

        if entry_arr[i]:
            in_position = True
            bars_in_trade = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits