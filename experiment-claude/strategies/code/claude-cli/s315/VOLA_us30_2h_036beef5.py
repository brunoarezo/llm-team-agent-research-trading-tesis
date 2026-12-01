import numpy as np
import pandas as pd

PARAM_SPACE = {
    "vol_n": (5, 30, "int"),
    "lookback": (40, 200, "int"),
    "q_low": (0.05, 0.35, "float"),
    "q_high": (0.55, 0.95, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, vol_n, lookback, q_low, q_high, hold_max):
    close = df["close"]
    log_ret = np.log(close / close.shift(1))

    realized_vol = log_ret.rolling(vol_n).std()

    roll_q_low = realized_vol.rolling(lookback).quantile(q_low)
    roll_q_high = realized_vol.rolling(lookback).quantile(q_high)

    sma_vol_n = close.rolling(vol_n).mean()

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["realized_vol"] = realized_vol
    out["roll_q_low"] = roll_q_low
    out["roll_q_high"] = roll_q_high
    out["sma_vol_n"] = sma_vol_n
    out["compression"] = (realized_vol < roll_q_low) & (close > sma_vol_n)
    out["expansion"] = realized_vol > roll_q_high
    return out


def generate_signals(df, vol_n, lookback, q_low, q_high, hold_max):
    ind = indicators(df, vol_n, lookback, q_low, q_high, hold_max)

    entries = ind["compression"].fillna(False)
    expansion = ind["expansion"].fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_position = 0

    entries_arr = entries.to_numpy()
    expansion_arr = expansion.to_numpy()
    final_entries = np.zeros(n, dtype=bool)
    final_exits = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entries_arr[i]:
                in_position = True
                bars_in_position = 0
                final_entries[i] = True
        else:
            bars_in_position += 1
            if expansion_arr[i] or bars_in_position >= hold_max:
                final_exits[i] = True
                in_position = False
                bars_in_position = 0

    entries_out = pd.Series(final_entries, index=df.index)
    exits_out = pd.Series(final_exits, index=df.index)

    return entries_out, exits_out