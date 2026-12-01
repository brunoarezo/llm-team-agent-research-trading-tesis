import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_len": (10, 150, "int"),
    "entry_k": (1.0, 3.0, "float"),
    "conf_bars": (3, 30, "int"),
    "max_hold_bars": (5, 60, "int"),
    "stop_k": (2.5, 6.0, "float"),
}


def indicators(df, ma_len, entry_k, conf_bars, max_hold_bars, stop_k):
    close = df["close"]
    low = df["low"]

    ma = close.rolling(window=ma_len, min_periods=ma_len).mean()
    std = close.rolling(window=ma_len, min_periods=ma_len).std(ddof=0)

    entry_band = ma - entry_k * std
    stop_band = ma - stop_k * std

    rolling_min_low = low.rolling(window=conf_bars, min_periods=conf_bars).min()
    is_local_extreme = low <= rolling_min_low

    out = pd.DataFrame(
        {
            "ma": ma,
            "std": std,
            "entry_band": entry_band,
            "stop_band": stop_band,
            "rolling_min_low": rolling_min_low,
            "is_local_extreme": is_local_extreme.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, ma_len, entry_k, conf_bars, max_hold_bars, stop_k):
    close = df["close"]
    ind = indicators(df, ma_len, entry_k, conf_bars, max_hold_bars, stop_k)

    ma = ind["ma"]
    entry_band = ind["entry_band"]
    stop_band = ind["stop_band"]
    is_local_extreme = ind["is_local_extreme"] >= 1.0

    valid = ma.notna() & entry_band.notna() & stop_band.notna()

    raw_entry = (close <= entry_band) & is_local_extreme & valid

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1

    close_vals = close.to_numpy()
    ma_vals = ma.to_numpy()
    stop_band_vals = stop_band.to_numpy()
    raw_entry_vals = raw_entry.to_numpy()

    for i in range(n):
        if not in_position:
            if raw_entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
        else:
            bars_held = i - entry_idx
            revert = close_vals[i] >= ma_vals[i] if not np.isnan(ma_vals[i]) else False
            broke = close_vals[i] <= stop_band_vals[i] if not np.isnan(stop_band_vals[i]) else False
            timed_out = bars_held >= max_hold_bars

            if revert or broke or timed_out:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1

    return entries, exits