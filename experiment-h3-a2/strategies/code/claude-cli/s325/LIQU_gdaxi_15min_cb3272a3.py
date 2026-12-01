import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n": (10, 40, "int"),
    "n_ma": (10, 40, "int"),
    "k": (1.5, 3.5, "float"),
    "v": (1.2, 3.0, "float"),
    "hold_bars": (2, 12, "int"),
}


def indicators(df, n, n_ma, k, v, hold_bars):
    close = df["close"]
    volume = df["volume"]

    ret = close.pct_change()
    ret_std = ret.rolling(n).std()
    z = ret / ret_std

    vol_mean = volume.rolling(n).mean()
    vol_ratio = volume / vol_mean

    ma = close.rolling(n_ma).mean()

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["ret_std"] = ret_std
    out["z"] = z
    out["vol_ratio"] = vol_ratio
    out["ma"] = ma
    out["close"] = close
    return out


def generate_signals(df, n, n_ma, k, v, hold_bars):
    ind = indicators(df, n, n_ma, k, v, hold_bars)

    close = df["close"]
    high = df["high"]

    crash_bar = (
        (ind["z"] < -k)
        & (ind["vol_ratio"] > v)
        & (close > ind["ma"])
    )

    signal_bar = crash_bar.shift(1).fillna(False)
    signal_high = high.shift(1)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = None
    entry_bar_high = None

    idx = df.index
    n_bars = len(idx)

    for i in range(n_bars):
        if not in_position:
            if bool(signal_bar.iloc[i]):
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_bar_high = signal_high.iloc[i]
        else:
            bars_since_entry = i - entry_idx
            hit_target = (
                not np.isnan(entry_bar_high) and close.iloc[i] > entry_bar_high
            )
            timed_out = bars_since_entry >= hold_bars
            if hit_target or timed_out:
                exits.iloc[i] = True
                in_position = False
                entry_idx = None
                entry_bar_high = None

    return entries, exits