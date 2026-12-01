import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "k": (0.5, 3.0, "float"),
    "vol_n": (10, 60, "int"),
    "vol_mult": (1.2, 4.0, "float"),
    "ma_n": (5, 40, "int"),
}


def indicators(df, atr_n, k, vol_n, vol_mult, ma_n):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]
    prev_close = close.shift(1)

    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    bar_return = close.pct_change()
    drop_threshold = -k * (atr / close)

    vol_avg = volume.rolling(vol_n, min_periods=vol_n).mean()
    vol_ratio = volume / vol_avg

    bar_range = (high - low).replace(0, np.nan)
    close_position = (close - low) / bar_range

    ma = close.rolling(ma_n, min_periods=ma_n).mean()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["bar_return"] = bar_return
    out["drop_threshold"] = drop_threshold
    out["vol_ratio"] = vol_ratio
    out["close_position"] = close_position
    out["ma"] = ma
    return out


def generate_signals(df, atr_n, k, vol_n, vol_mult, ma_n):
    ind = indicators(df, atr_n, k, vol_n, vol_mult, ma_n)
    close = df["close"]
    high = df["high"]

    cond_drop = ind["bar_return"] < ind["drop_threshold"]
    cond_vol = ind["vol_ratio"] > vol_mult
    cond_close_low = ind["close_position"] < 0.33

    entries = (cond_drop & cond_vol & cond_close_low).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_arr = close.to_numpy()
    high_arr = high.to_numpy()
    ma_arr = ind["ma"].to_numpy()

    hold_max = max(int(ma_n), int(atr_n))  # placeholder, overwritten below

    for i in entry_idx:
        entry_high = high_arr[i]
        exit_i = None
        j_limit = min(i + hold_max, n - 1)
        for j in range(i + 1, n):
            if close_arr[j] > entry_high:
                exit_i = j
                break
            ma_j = ma_arr[j]
            if not np.isnan(ma_j) and close_arr[j] > ma_j:
                exit_i = j
                break
            if j - i >= hold_max:
                exit_i = j
                break
        if exit_i is not None:
            exits.iloc[exit_i] = True

    return entries, exits