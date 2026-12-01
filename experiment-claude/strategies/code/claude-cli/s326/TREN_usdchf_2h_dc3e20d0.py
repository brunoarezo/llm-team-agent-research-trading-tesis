import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_lenta": (100, 300, "int"),
    "bb_n": (10, 40, "int"),
    "bb_k": (1.5, 3.0, "float"),
    "max_hold": (10, 60, "int"),
}


def indicators(df, ma_lenta, bb_n, bb_k, max_hold):
    close = df["close"]

    ma_lenta_line = close.rolling(ma_lenta).mean()

    bb_mid = close.rolling(bb_n).mean()
    bb_std = close.rolling(bb_n).std()
    bb_lower = bb_mid - bb_k * bb_std
    bb_upper = bb_mid + bb_k * bb_std

    out = pd.DataFrame(index=df.index)
    out["ma_lenta"] = ma_lenta_line
    out["bb_mid"] = bb_mid
    out["bb_lower"] = bb_lower
    out["bb_upper"] = bb_upper
    out["uptrend"] = close > ma_lenta_line
    out["dist_to_lower"] = close - bb_lower
    return out


def generate_signals(df, ma_lenta, bb_n, bb_k, max_hold):
    close = df["close"]
    ind = indicators(df, ma_lenta, bb_n, bb_k, max_hold)

    uptrend = ind["uptrend"]
    below_lower = close < ind["bb_lower"]

    raw_entry = (uptrend & below_lower).fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1

    close_vals = close.values
    mid_vals = ind["bb_mid"].values
    raw_entry_vals = raw_entry.values
    n = len(df)

    for i in range(n):
        if not in_position:
            if raw_entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
        else:
            bars_held = i - entry_idx
            mid = mid_vals[i]
            back_above_mid = (not np.isnan(mid)) and (close_vals[i] > mid)
            timed_out = bars_held >= max_hold

            if back_above_mid or timed_out:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1

    return entries, exits