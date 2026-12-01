import pandas as pd
import numpy as np

PARAM_SPACE = {
    "drop_bars": (2, 10, "int"),
    "k_atr": (1.5, 5.0, "float"),
    "tic_mult": (1.2, 4.0, "float"),
    "target_atr": (0.5, 2.5, "float"),
    "hold_max": (4, 40, "int"),
}


def indicators(df, drop_bars, k_atr, tic_mult, target_atr, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(window=96, min_periods=96).mean()
    vol_ma = volume.rolling(window=96, min_periods=96).mean()

    ret_n = close / close.shift(drop_bars) - 1
    atr_rel = atr / close
    tics_rel = volume / vol_ma
    closed_off_low = close > low

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_rel"] = atr_rel
    out["ret_n"] = ret_n
    out["tics_rel"] = tics_rel
    out["closed_off_low"] = closed_off_low
    out["drop_threshold"] = -k_atr * atr_rel
    return out


def generate_signals(df, drop_bars, k_atr, tic_mult, target_atr, hold_max):
    ind = indicators(df, drop_bars, k_atr, tic_mult, target_atr, hold_max)

    close = df["close"]

    entries = (
        (ind["ret_n"] <= ind["drop_threshold"])
        & (ind["tics_rel"] >= tic_mult)
        & ind["closed_off_low"]
    )
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_close = np.nan
    entry_atr_rel = np.nan
    stop_atr = 2.0

    close_vals = close.values
    atr_rel_vals = ind["atr_rel"].values
    entries_vals = entries.values

    for i in range(n):
        if not in_position:
            if entries_vals[i]:
                in_position = True
                entry_idx = i
                entry_close = close_vals[i]
                entry_atr_rel = atr_rel_vals[i]
        else:
            bars_held = i - entry_idx
            if np.isnan(entry_atr_rel):
                target_price = np.inf
                stop_price = -np.inf
            else:
                target_price = entry_close * (1 + target_atr * entry_atr_rel)
                stop_price = entry_close * (1 - stop_atr * entry_atr_rel)

            hit_target = close_vals[i] >= target_price
            hit_stop = close_vals[i] <= stop_price
            hit_time = bars_held >= hold_max

            if hit_target or hit_stop or hit_time:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_close = np.nan
                entry_atr_rel = np.nan

    return entries, exits