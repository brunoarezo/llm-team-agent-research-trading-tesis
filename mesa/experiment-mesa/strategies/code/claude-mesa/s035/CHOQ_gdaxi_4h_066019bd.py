import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "k_jump": (0.4, 2.2, "float"),
    "vol_cap": (0.10, 0.24, "float"),
    "hold_max": (5, 18, "int"),
}


def indicators(df, k_jump, vol_cap, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)

    atr30 = tr.rolling(30).mean().shift(1)

    jump = (close - prev_close) / atr30.clip(lower=1e-8)

    log_ret = np.log(close / prev_close)
    rv200 = log_ret.rolling(200).std() * math.sqrt(1518.0)
    rv200 = rv200.shift(1)

    sma6 = close.rolling(6).mean()

    out = pd.DataFrame(index=df.index)
    out["atr30"] = atr30
    out["jump"] = jump
    out["rv200"] = rv200
    out["sma6"] = sma6
    return out


def generate_signals(df, k_jump, vol_cap, hold_max):
    ind = indicators(df, k_jump, vol_cap, hold_max)
    close = df["close"]

    atr30_valid = ind["atr30"].notna()
    rv200_valid = ind["rv200"].notna()
    sma6_valid = ind["sma6"].notna()

    long_gate = (
        (ind["jump"] >= k_jump)
        & (ind["rv200"] <= vol_cap)
        & atr30_valid
        & rv200_valid
    )

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1

    for i in range(n):
        if not in_position:
            if long_gate.iloc[i] and sma6_valid.iloc[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
        else:
            bars_held = i - entry_idx
            below_sma = sma6_valid.iloc[i] and (close.iloc[i] < ind["sma6"].iloc[i])
            if below_sma or bars_held >= hold_max:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1

    return entries, exits