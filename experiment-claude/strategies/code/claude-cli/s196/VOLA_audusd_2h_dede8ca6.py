import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "k_range": (1.2, 3.0, "float"),
    "recup_min": (0.5, 0.9, "float"),
    "hold_max": (3, 20, "int"),
}


def indicators(df, atr_n, k_range, recup_min, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    rng = high - low
    atr = rng.rolling(atr_n).mean()

    prev_rng = rng.shift(1)

    recup = (close - low) / rng.replace(0, np.nan)

    is_extreme_range = rng > (k_range * atr)
    is_bearish = close < open_
    is_recovered = recup > recup_min
    is_shock = prev_rng < atr

    out = pd.DataFrame(index=df.index)
    out["range"] = rng
    out["atr"] = atr
    out["prev_range"] = prev_rng
    out["recup_ratio"] = recup
    out["is_extreme_range"] = is_extreme_range
    out["is_bearish"] = is_bearish
    out["is_recovered"] = is_recovered
    out["is_shock"] = is_shock
    out["entry_bar_high"] = high

    return out


def generate_signals(df, atr_n, k_range, recup_min, hold_max):
    ind = indicators(df, atr_n, k_range, recup_min, hold_max)

    entry_cond = (
        ind["is_extreme_range"]
        & ind["is_bearish"]
        & ind["is_recovered"]
        & ind["is_shock"]
    )
    entry_cond = entry_cond.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close = df["close"].values
    high = df["high"].values
    entry_cond_arr = entry_cond.values

    in_position = False
    bars_in_pos = 0
    entry_high = np.nan

    for i in range(n):
        if in_position:
            bars_in_pos += 1
            if close[i] > entry_high or bars_in_pos >= hold_max:
                exits.iloc[i] = True
                in_position = False
                bars_in_pos = 0
                entry_high = np.nan

        if not in_position and entry_cond_arr[i]:
            entries.iloc[i] = True
            in_position = True
            bars_in_pos = 0
            entry_high = high[i]

    return entries, exits