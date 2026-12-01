import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (10, 60, "int"),
    "contract_q": (0.4, 1.0, "float"),
    "salida_n": (5, 40, "int"),
    "hold_max": (10, 120, "int"),
}


def indicators(df, donchian_n, contract_q, salida_n, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    donchian_high = high.rolling(donchian_n).max()
    donchian_low = low.rolling(donchian_n).min()
    donchian_range = donchian_high - donchian_low

    range_median_100 = donchian_range.rolling(100).median()
    contraction_threshold = contract_q * range_median_100

    prev_donchian_high = donchian_high.shift(1)

    exit_low = low.rolling(salida_n).min()
    prev_exit_low = exit_low.shift(1)

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["donchian_low"] = donchian_low
    out["donchian_range"] = donchian_range
    out["range_median_100"] = range_median_100
    out["contraction_threshold"] = contraction_threshold
    out["prev_donchian_high"] = prev_donchian_high
    out["exit_low"] = exit_low
    out["prev_exit_low"] = prev_exit_low
    out["is_contracted"] = donchian_range < contraction_threshold
    out["breaks_out"] = close > prev_donchian_high

    return out


def generate_signals(df, donchian_n, contract_q, salida_n, hold_max):
    ind = indicators(df, donchian_n, contract_q, salida_n, hold_max)

    close = df["close"]

    is_contracted = ind["is_contracted"]
    breaks_out = ind["breaks_out"]

    valid = ind["range_median_100"].notna() & ind["prev_donchian_high"].notna()

    entries = (is_contracted & breaks_out & valid).fillna(False)

    exit_signal = (close < ind["prev_exit_low"]).fillna(False)

    entries = entries.astype(bool)
    exit_signal = exit_signal.astype(bool)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    entries_arr = entries.to_numpy()
    exit_signal_arr = exit_signal.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_held += 1
            if exit_signal_arr[i] or bars_held >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_held = 0
        else:
            if entries_arr[i]:
                in_position = True
                bars_held = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits