import pandas as pd
import numpy as np

PARAM_SPACE = {
    "bb_n": (10, 40, "int"),
    "bb_k": (1.5, 3.5, "float"),
    "sma_long": (100, 300, "int"),
    "max_hold": (5, 40, "int"),
}


def indicators(df, bb_n, bb_k, sma_long, max_hold):
    close = df["close"]

    bb_mid = close.rolling(bb_n).mean()
    bb_std = close.rolling(bb_n).std()
    bb_lower = bb_mid - bb_k * bb_std
    bb_upper = bb_mid + bb_k * bb_std

    sma_l = close.rolling(sma_long).mean()

    out = pd.DataFrame(index=df.index)
    out["bb_mid"] = bb_mid
    out["bb_std"] = bb_std
    out["bb_lower"] = bb_lower
    out["bb_upper"] = bb_upper
    out["sma_long"] = sma_l
    out["close"] = close
    return out


def generate_signals(df, bb_n, bb_k, sma_long, max_hold):
    ind = indicators(df, bb_n, bb_k, sma_long, max_hold)
    close = df["close"]

    below_lower = close < ind["bb_lower"]
    above_long_sma = close > ind["sma_long"]

    raw_entry = below_lower & above_long_sma
    raw_entry = raw_entry.fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    close_vals = close.values
    mid_vals = ind["bb_mid"].values
    raw_entry_vals = raw_entry.values

    for i in range(len(df)):
        if not in_position:
            if raw_entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            mid_val = mid_vals[i]
            back_above_mid = (not np.isnan(mid_val)) and (close_vals[i] > mid_val)
            time_stop = bars_in_trade >= max_hold

            if back_above_mid or time_stop:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0

    return entries, exits