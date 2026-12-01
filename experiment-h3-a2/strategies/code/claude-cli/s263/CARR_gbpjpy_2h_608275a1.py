import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_hour": (10, 18, "int"),
    "vol_n": (5, 20, "int"),
    "vol_pct": (0.3, 0.7, "float"),
    "ma_n": (10, 60, "int"),
    "hold_bars": (4, 12, "int"),
}


def indicators(df, entry_hour, vol_n, vol_pct, ma_n, hold_bars):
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

    atr = tr.rolling(window=vol_n, min_periods=vol_n).mean()

    vol_rank = atr.rolling(window=250, min_periods=vol_n).apply(
        lambda x: (x[:-1] <= x[-1]).mean() if len(x) > 1 else np.nan,
        raw=True,
    )

    ma = close.rolling(window=ma_n, min_periods=ma_n).mean()

    hour = df.index.hour
    is_entry_hour = pd.Series(hour == entry_hour, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr"] = atr
    out["vol_rank"] = vol_rank
    out["ma"] = ma
    out["close_above_ma"] = close > ma
    out["is_entry_hour"] = is_entry_hour
    return out


def generate_signals(df, entry_hour, vol_n, vol_pct, ma_n, hold_bars):
    ind = indicators(df, entry_hour, vol_n, vol_pct, ma_n, hold_bars)

    low_vol = ind["vol_rank"] <= vol_pct
    trend_ok = ind["close_above_ma"]
    entry_time = ind["is_entry_hour"]

    entries = entry_time & low_vol & trend_ok
    entries = entries.fillna(False)

    n = len(df)
    entry_idx = np.flatnonzero(entries.to_numpy())
    exit_arr = np.zeros(n, dtype=bool)

    for i in entry_idx:
        exit_pos = i + hold_bars
        if exit_pos < n:
            exit_arr[exit_pos] = True

    exits = pd.Series(exit_arr, index=df.index)

    return entries, exits