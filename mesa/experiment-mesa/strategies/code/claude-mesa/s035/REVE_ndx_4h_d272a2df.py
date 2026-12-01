import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k_dev": (0.8, 2.0, "float"),
    "w_struct": (60, 300, "int"),
    "hold_max": (6, 12, "int"),
}


def indicators(df, k_dev, w_struct, hold_max):
    close = df["close"]

    med100 = close.rolling(100, min_periods=100).median()
    d = (med100 - close) / med100.clip(lower=1e-8)

    std_d = d.shift(1).rolling(250, min_periods=250).std()
    z_dev = d / std_d.clip(lower=1e-8)

    sma_w = close.rolling(w_struct, min_periods=w_struct).mean()
    half = max(int(w_struct // 2), 1)
    sma_w_prev = sma_w.shift(half)

    sma12 = close.rolling(12, min_periods=12).mean()

    out = pd.DataFrame(index=df.index)
    out["med100"] = med100
    out["d"] = d
    out["std_d"] = std_d
    out["z_dev"] = z_dev
    out["sma_w"] = sma_w
    out["sma_w_prev"] = sma_w_prev
    out["sma12"] = sma12
    return out


def generate_signals(df, k_dev, w_struct, hold_max):
    close = df["close"]
    ind = indicators(df, k_dev, w_struct, hold_max)

    z_dev = ind["z_dev"]
    sma_w = ind["sma_w"]
    sma_w_prev = ind["sma_w_prev"]
    sma12 = ind["sma12"]

    gate = (close > sma_w) & (sma_w > sma_w_prev)
    raw_signal = (z_dev >= k_dev) & gate

    valid = (
        ind["med100"].notna()
        & ind["std_d"].notna()
        & ind["sma_w"].notna()
        & ind["sma_w_prev"].notna()
        & ind["sma12"].notna()
    )
    raw_signal = raw_signal & valid

    above_sma12 = close > sma12

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_position = 0
    entry_idx = -1
    # Tracks whether the close has crossed above its 12-bar SMA since
    # the last exit (required before allowing a new episode entry).
    armed = True

    close_vals = close.values
    sma12_vals = sma12.values
    raw_vals = raw_signal.values
    above_vals = above_sma12.values
    valid12 = ind["sma12"].notna().values

    for i in range(n):
        if in_position:
            bars_in_position += 1
            exit_cond_cross = valid12[i] and above_vals[i]
            exit_cond_hold = bars_in_position >= hold_max
            if exit_cond_cross or exit_cond_hold:
                exits.iloc[i] = True
                in_position = False
                bars_in_position = 0
                armed = False
        else:
            if valid12[i] and above_vals[i]:
                armed = True

            if raw_vals[i] and armed:
                entries.iloc[i] = True
                in_position = True
                bars_in_position = 0
                entry_idx = i

    return entries, exits