import pandas as pd
import numpy as np

PARAM_SPACE = {
    "drop_bars": (3, 12, "int"),
    "k_drop": (1.0, 4.0, "float"),
    "exit_bars": (5, 40, "int"),
    "hold_max": (10, 80, "int"),
    "stop_mult": (1.0, 5.0, "float"),
}


def indicators(df, drop_bars, k_drop, exit_bars, hold_max, stop_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    atr_pct = (high - low).rolling(100).mean() / close

    ret_n = close / close.shift(drop_bars) - 1

    drop_threshold = -k_drop * atr_pct * np.sqrt(drop_bars)

    vol_median = volume.rolling(100).median()

    pre_cascade_high = high.shift(1).rolling(exit_bars).max()

    out = pd.DataFrame(index=df.index)
    out["atr_pct"] = atr_pct
    out["ret_n"] = ret_n
    out["drop_threshold"] = drop_threshold
    out["vol_median"] = vol_median
    out["pre_cascade_high"] = pre_cascade_high
    return out


def generate_signals(df, drop_bars, k_drop, exit_bars, hold_max, stop_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    ind = indicators(df, drop_bars, k_drop, exit_bars, hold_max, stop_mult)

    cond_drop = ind["ret_n"] <= ind["drop_threshold"]
    cond_volume = volume > ind["vol_median"]
    cond_absorption = close > low

    entries = (cond_drop & cond_volume & cond_absorption).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    stop_price = np.nan
    target_price = np.nan

    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    atr_pct_arr = ind["atr_pct"].to_numpy()
    pre_cascade_high_arr = ind["pre_cascade_high"].to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            hit_target = close_arr[i] >= target_price
            hit_stop = close_arr[i] <= stop_price
            hit_time = bars_held >= hold_max

            if hit_target or hit_stop or hit_time:
                exits_arr[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
                stop_price = np.nan
                target_price = np.nan
                continue

        if (not in_position) and entries_arr[i]:
            in_position = True
            entry_idx = i
            entry_price = close_arr[i]
            atrp = atr_pct_arr[i]
            if np.isnan(atrp):
                atrp = 0.0
            stop_price = entry_price * (1 - stop_mult * atrp)
            tgt = pre_cascade_high_arr[i]
            target_price = tgt if not np.isnan(tgt) else entry_price

    exits = pd.Series(exits_arr, index=df.index)
    entries = entries & (~exits)

    return entries, exits