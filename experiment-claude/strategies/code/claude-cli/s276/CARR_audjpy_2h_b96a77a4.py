import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (50, 300, "int"),
    "conf_n": (3, 30, "int"),
    "hold_max": (10, 120, "int"),
    "stop_n": (5, 40, "int"),
}


def indicators(df, ma_n, conf_n, hold_max, stop_n):
    close = df["close"]
    low = df["low"]

    sma = close.rolling(ma_n, min_periods=ma_n).mean()
    close_shifted = close.shift(conf_n)
    momentum = close - close_shifted

    above_anchor = close > sma
    rising_anchor = close > close_shifted

    stop_level = low.rolling(stop_n, min_periods=stop_n).min().shift(1)

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["close_shifted"] = close_shifted
    out["momentum"] = momentum
    out["above_anchor"] = above_anchor.astype(float)
    out["rising_anchor"] = rising_anchor.astype(float)
    out["stop_level"] = stop_level
    return out


def generate_signals(df, ma_n, conf_n, hold_max, stop_n):
    close = df["close"]
    low = df["low"]

    sma = close.rolling(ma_n, min_periods=ma_n).mean()
    close_shifted = close.shift(conf_n)

    above_anchor = close > sma
    rising_anchor = close > close_shifted

    condition = above_anchor & rising_anchor
    condition = condition.fillna(False)

    prev_condition = condition.shift(1).fillna(False)

    # La entrada se dispara en la primera barra que cumple ambas condiciones
    # tras no cumplirlas (re-arme automático al perderse y recuperarse).
    raw_entries = condition & (~prev_condition)

    stop_level = low.rolling(stop_n, min_periods=stop_n).min().shift(1)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_vals = close.values
    sma_vals = sma.values
    stop_vals = stop_level.values
    raw_entries_vals = raw_entries.values

    in_position = False
    bars_in_trade = 0

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            lost_anchor = (not np.isnan(sma_vals[i])) and close_vals[i] < sma_vals[i]
            time_exit = bars_in_trade >= hold_max
            stop_hit = (not np.isnan(stop_vals[i])) and close_vals[i] < stop_vals[i]

            if lost_anchor or time_exit or stop_hit:
                exits[i] = True
                in_position = False
                bars_in_trade = 0
            continue

        if raw_entries_vals[i]:
            entries[i] = True
            in_position = True
            bars_in_trade = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits