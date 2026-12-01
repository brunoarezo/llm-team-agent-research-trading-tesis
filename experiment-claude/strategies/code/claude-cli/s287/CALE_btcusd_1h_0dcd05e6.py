import pandas as pd
import numpy as np

PARAM_SPACE = {
    "act_ratio": (0.3, 0.9, "float"),
    "act_n": (10, 60, "int"),
    "ma_n": (10, 60, "int"),
    "hold_bars": (4, 24, "int"),
}


def indicators(df, act_ratio, act_n, ma_n, hold_bars):
    out = pd.DataFrame(index=df.index)

    is_weekend = df.index.dayofweek.isin([5, 6])
    out["is_weekend"] = is_weekend.astype(float)

    vol_prev = df["volume"].shift(1)
    med_vol = df["volume"].shift(1).rolling(act_n, min_periods=act_n).median()
    out["vol_prev"] = vol_prev
    out["med_vol"] = med_vol
    out["act_ratio_value"] = vol_prev / med_vol

    ma = df["close"].shift(1).rolling(ma_n, min_periods=ma_n).mean()
    out["ma"] = ma
    out["close_prev"] = df["close"].shift(1)

    prior_high = df["close"].shift(1).rolling(hold_bars, min_periods=hold_bars).max()
    out["prior_high"] = prior_high

    return out


def generate_signals(df, act_ratio, act_n, ma_n, hold_bars):
    ind = indicators(df, act_ratio, act_n, ma_n, hold_bars)

    is_weekend = df.index.dayofweek.isin([5, 6])
    low_activity = ind["act_ratio_value"] < act_ratio
    below_ma = ind["close_prev"] < ind["ma"]

    entry_cond = pd.Series(is_weekend, index=df.index) & low_activity & below_ma
    entry_cond = entry_cond.fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    dow = df.index.dayofweek.to_numpy()
    close_vals = df["close"].to_numpy()
    prior_high_vals = ind["prior_high"].to_numpy()
    entry_cond_vals = entry_cond.to_numpy()

    in_position = False
    entry_idx = -1
    target_price = np.nan

    for i in range(n):
        if in_position:
            bars_since = i - entry_idx
            is_sunday = dow[i] == 6
            is_last_of_weekend = is_sunday and (i == n - 1 or dow[i + 1] != 6)

            hit_target = (not np.isnan(target_price)) and (close_vals[i] > target_price)
            time_exit = bars_since >= hold_bars

            if hit_target or time_exit or is_last_of_weekend:
                exits[i] = True
                in_position = False
                entry_idx = -1
                target_price = np.nan
                continue

        if (not in_position) and entry_cond_vals[i]:
            entries[i] = True
            in_position = True
            entry_idx = i
            target_price = prior_high_vals[i]

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits