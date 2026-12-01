import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "atr_len": (10, 40, "int"),
    "k_drop": (0.3, 2.5, "float"),
    "slow_len": (20, 100, "int"),
    "hold_max": (4, 48, "int"),
    "close_low_frac": (0.15, 0.5, "float"),
}


def indicators(df, atr_len, k_drop, slow_len, hold_max, close_low_frac):
    eps = 1e-9

    high = df["high"]
    low = df["low"]
    close = df["close"]

    tr = high - low
    atr = tr.rolling(atr_len).mean().shift(1)

    ret = close / close.shift(1) - 1
    drop_size = close.shift(1) - close
    drop_ratio = drop_size / (atr + eps)

    close_pos_in_range = (close - low) / (high - low + eps)

    slow_mean = close.rolling(slow_len).mean().shift(1)

    dow = df.index.dayofweek
    is_weekend = pd.Series(dow >= 5, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["atr"] = atr
    out["ret"] = ret
    out["drop_size"] = drop_size
    out["drop_ratio"] = drop_ratio
    out["close_pos_in_range"] = close_pos_in_range
    out["slow_mean"] = slow_mean
    out["is_weekend"] = is_weekend.astype(float)
    out["close_low_frac_param"] = close_low_frac
    out["k_drop_param"] = k_drop
    out["hold_max_param"] = float(hold_max)

    return out


def generate_signals(df, atr_len, k_drop, slow_len, hold_max, close_low_frac):
    eps = 1e-9

    high = df["high"].values
    low = df["low"].values
    close = df["close"].values
    n = len(df)

    tr = pd.Series(high - low, index=df.index)
    atr = tr.rolling(atr_len).mean().shift(1).values

    close_s = df["close"]
    ret = (close_s / close_s.shift(1) - 1).values
    prev_close = close_s.shift(1).values
    drop_size = prev_close - close

    close_pos_in_range = (close - low) / ((high - low) + eps)

    slow_mean = close_s.rolling(slow_len).mean().shift(1).values

    dow = df.index.dayofweek
    is_weekend = (dow >= 5)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    entry_low = np.nan
    entry_atr = np.nan
    pre_drop_close = np.nan
    bars_in_trade = 0

    for i in range(n):
        if not in_position:
            if (
                not np.isnan(atr[i])
                and not np.isnan(ret[i])
                and not np.isnan(slow_mean[i])
                and ret[i] < 0
                and drop_size[i] > k_drop * atr[i]
                and close_pos_in_range[i] < close_low_frac
                and is_weekend[i]
                and close[i] > slow_mean[i]
            ):
                entries[i] = True
                in_position = True
                entry_idx = i
                entry_low = low[i]
                entry_atr = atr[i]
                pre_drop_close = prev_close[i]
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            recovered = close[i] > pre_drop_close
            timed_out = bars_in_trade >= hold_max
            stop_hit = (
                not np.isnan(entry_atr)
                and close[i] < (entry_low - 0.5 * entry_atr)
            )

            if recovered or timed_out or stop_hit:
                exits[i] = True
                in_position = False
                entry_idx = -1
                entry_low = np.nan
                entry_atr = np.nan
                pre_drop_close = np.nan
                bars_in_trade = 0

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)

    return entries_s, exits_s