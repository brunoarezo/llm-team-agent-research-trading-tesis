import pandas as pd
import numpy as np

PARAM_SPACE = {
    "close_hour": (18, 23, "int"),
    "close_range_pct": (0.1, 0.5, "float"),
    "hold_bars": (1, 5, "int"),
}


def indicators(df, close_hour, close_range_pct, hold_bars):
    hours = df.index.hour
    session_id = df.index.normalize()

    close_s = df["close"]
    high_s = df["high"]
    low_s = df["low"]

    session_high = high_s.groupby(session_id).cummax()
    session_low = low_s.groupby(session_id).cummin()

    day_range = session_high - session_low
    close_pos = (close_s - session_low) / day_range.replace(0.0, np.nan)

    log_ret = np.log(close_s / close_s.shift(1))
    realized_vol = log_ret.rolling(48).std()
    vol_pctile = realized_vol.rolling(500).apply(
        lambda x: (x < x.iloc[-1]).sum() / len(x), raw=False
    )

    is_close_bar = hours == close_hour

    out = pd.DataFrame(index=df.index)
    out["close_pos"] = close_pos
    out["realized_vol"] = realized_vol
    out["vol_pctile"] = vol_pctile
    out["is_close_bar"] = is_close_bar
    return out


def generate_signals(df, close_hour, close_range_pct, hold_bars):
    ind = indicators(df, close_hour, close_range_pct, hold_bars)

    weak_close = ind["close_pos"] < close_range_pct
    low_vol = ind["vol_pctile"] < 0.90

    entries = ind["is_close_bar"] & weak_close & low_vol
    entries = entries.fillna(False).astype(bool)

    n = len(df)
    exit_arr = np.zeros(n, dtype=bool)
    entry_idx = np.flatnonzero(entries.to_numpy())
    exit_idx = entry_idx + hold_bars
    exit_idx = exit_idx[exit_idx < n]
    exit_arr[exit_idx] = True

    exits = pd.Series(exit_arr, index=df.index)

    entries = entries & ~exits

    return entries, exits