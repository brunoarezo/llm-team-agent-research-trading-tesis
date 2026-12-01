import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n": (5, 60, "int"),
    "p": (0.5, 0.95, "float"),
    "vol_q": (0.3, 0.7, "float"),
    "close_frac": (0.3, 0.7, "float"),
    "h": (3, 30, "int"),
}


def indicators(df, n, p, vol_q, close_frac, h):
    high = df["high"]
    low = df["low"]
    close = df["close"]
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

    tr_thresh = tr.rolling(n, min_periods=n).quantile(p)
    vol_thresh = volume.rolling(n, min_periods=n).quantile(vol_q)

    rng = high - low
    range_pos = (close - low) / rng
    range_pos = range_pos.where(rng > 0)

    mid = (high + low) / 2.0

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["tr_thresh"] = tr_thresh
    out["vol_thresh"] = vol_thresh
    out["range_pos"] = range_pos
    out["mid"] = mid
    return out


def generate_signals(df, n, p, vol_q, close_frac, h):
    ind = indicators(df, n, p, vol_q, close_frac, h)

    tr = ind["tr"].values
    tr_thresh = ind["tr_thresh"].values
    vol_thresh = ind["vol_thresh"].values
    range_pos = ind["range_pos"].values
    mid = ind["mid"].values
    volume = df["volume"].values
    close = df["close"].values

    valid = (
        ~np.isnan(tr)
        & ~np.isnan(tr_thresh)
        & ~np.isnan(vol_thresh)
        & ~np.isnan(range_pos)
    )
    signal_bar = valid & (tr > tr_thresh) & (volume < vol_thresh) & (range_pos < close_frac)

    n_bars = len(df)
    entries = np.zeros(n_bars, dtype=bool)
    exits = np.zeros(n_bars, dtype=bool)

    in_position = False
    entry_mid = np.nan
    bars_since_entry = 0

    for i in range(n_bars):
        if in_position:
            bars_since_entry += 1
            exit_now = False

            if not np.isnan(entry_mid) and close[i] > entry_mid:
                exit_now = True
            elif bars_since_entry >= h:
                exit_now = True
            elif signal_bar[i]:
                exit_now = True

            if exit_now:
                exits[i] = True
                in_position = False
                entry_mid = np.nan
                bars_since_entry = 0
        else:
            if signal_bar[i]:
                entries[i] = True
                in_position = True
                entry_mid = mid[i]
                bars_since_entry = 0

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s