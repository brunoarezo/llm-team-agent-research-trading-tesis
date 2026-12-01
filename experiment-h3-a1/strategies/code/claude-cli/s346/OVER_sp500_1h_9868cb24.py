import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "vol_mult": (1.0, 3.0, "float"),
    "max_bars": (3, 30, "int"),
    "session_hour": (10, 20, "int"),
}


def indicators(df, atr_n, vol_mult, max_bars, session_hour):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    tr = tr.fillna(high - low)

    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()
    atr_median60 = atr.rolling(window=60, min_periods=60).median()

    midpoint = (high + low) / 2.0
    is_weak_close = close < midpoint
    is_session_bar = df.index.hour == session_hour
    is_session_bar = pd.Series(is_session_bar, index=df.index)

    vol_ok = atr <= (vol_mult * atr_median60)

    raw_entry = (
        is_session_bar
        & is_weak_close
        & vol_ok
        & atr.notna()
        & atr_median60.notna()
    )

    out = pd.DataFrame(
        {
            "true_range": tr,
            "atr": atr,
            "atr_median60": atr_median60,
            "midpoint": midpoint,
            "is_weak_close": is_weak_close.astype(float),
            "is_session_bar": is_session_bar.astype(float),
            "vol_ok": vol_ok.astype(float),
            "raw_entry": raw_entry.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_n, vol_mult, max_bars, session_hour):
    ind = indicators(df, atr_n, vol_mult, max_bars, session_hour)
    high = df["high"]
    close = df["close"]
    n = len(df)

    raw_entry = ind["raw_entry"].fillna(0).astype(bool).to_numpy()
    close_vals = close.to_numpy()
    high_vals = high.to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_high = None
    exit_deadline = None

    for i in range(n):
        if in_position:
            if close_vals[i] > entry_high or i >= exit_deadline:
                exits[i] = True
                in_position = False
                entry_high = None
                exit_deadline = None
            continue

        if raw_entry[i]:
            entries[i] = True
            in_position = True
            entry_high = high_vals[i]
            exit_deadline = min(i + max_bars, n - 1)

    if in_position:
        exits[-1] = True

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits