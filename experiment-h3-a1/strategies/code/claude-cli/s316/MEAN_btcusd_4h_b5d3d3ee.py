import pandas as pd
import numpy as np

PARAM_SPACE = {
    "down_n": (2, 8, "int"),
    "drop_pct": (2.0, 12.0, "float"),
    "vol_ratio": (0.3, 1.2, "float"),
    "hold_bars": (2, 12, "int"),
}


def indicators(df, down_n, drop_pct, vol_ratio, hold_bars):
    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    volume = df["volume"]

    is_down = (close < open_).astype(float)
    down_streak = is_down.rolling(down_n).sum()
    all_down = down_streak >= down_n

    ret_tramo = close / close.shift(down_n) - 1.0

    avg_vol_tramo = volume.shift(1).rolling(down_n).mean()
    last_vol = volume
    vol_contraction_ratio = last_vol / avg_vol_tramo

    first_bar_high = high.shift(down_n - 1)

    out = pd.DataFrame(index=df.index)
    out["down_streak"] = down_streak
    out["ret_tramo_pct"] = ret_tramo * 100.0
    out["vol_contraction_ratio"] = vol_contraction_ratio
    out["first_bar_high"] = first_bar_high
    out["all_down"] = all_down.astype(bool)
    return out


def generate_signals(df, down_n, drop_pct, vol_ratio, hold_bars):
    ind = indicators(df, down_n, drop_pct, vol_ratio, hold_bars)

    entry_condition = (
        ind["all_down"]
        & (ind["ret_tramo_pct"] < -drop_pct)
        & (ind["vol_contraction_ratio"] < vol_ratio)
    )
    entry_condition = entry_condition.fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    n = len(df)
    close = df["close"].values
    first_bar_high = ind["first_bar_high"].values
    entry_cond_vals = entry_condition.values

    in_position = False
    entry_idx = -1

    for i in range(n):
        if not in_position:
            if entry_cond_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
        else:
            bars_held = i - entry_idx
            target_high = first_bar_high[entry_idx]
            recovered = (not np.isnan(target_high)) and (close[i] > target_high)
            if bars_held >= hold_bars or recovered:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1

    entries = entries.astype(bool)
    exits = exits.astype(bool)
    return entries, exits