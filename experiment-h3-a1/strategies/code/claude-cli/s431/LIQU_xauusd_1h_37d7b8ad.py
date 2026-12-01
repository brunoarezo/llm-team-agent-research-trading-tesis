import pandas as pd
import numpy as np

PARAM_SPACE = {
    "thin_start": (18, 24, "int"),
    "lookback": (4, 20, "int"),
    "drop_mult": (0.5, 2.5, "float"),
    "hold_bars": (2, 10, "int"),
}


def _atr(df, period=14):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(period, min_periods=period).mean()
    return atr


def indicators(df, thin_start, lookback, drop_mult, hold_bars):
    atr14 = _atr(df, 14).shift(1)

    rolling_min_close = df["close"].rolling(lookback, min_periods=lookback).min()
    is_rolling_min = df["close"] <= rolling_min_close

    bar_drop = df["open"] - df["close"]
    drop_threshold = drop_mult * atr14

    hour = df.index.hour
    thin_hours = [(thin_start + i) % 24 for i in range(4)]
    in_thin_window = pd.Series(hour, index=df.index).isin(thin_hours)

    out = pd.DataFrame(index=df.index)
    out["atr14"] = atr14
    out["rolling_min_close"] = rolling_min_close
    out["is_rolling_min"] = is_rolling_min.astype(float)
    out["bar_drop"] = bar_drop
    out["drop_threshold"] = drop_threshold
    out["in_thin_window"] = in_thin_window.astype(float)
    return out


def generate_signals(df, thin_start, lookback, drop_mult, hold_bars):
    ind = indicators(df, thin_start, lookback, drop_mult, hold_bars)

    cond_window = ind["in_thin_window"] > 0
    cond_min = ind["is_rolling_min"] > 0
    cond_drop = ind["bar_drop"] > ind["drop_threshold"]

    valid = ind["atr14"].notna() & ind["rolling_min_close"].notna()

    entries = cond_window & cond_min & cond_drop & valid
    entries = entries.fillna(False)

    n = len(df)
    entry_idx = np.flatnonzero(entries.to_numpy())
    high = df["high"].to_numpy()
    close = df["close"].to_numpy()

    exits = np.zeros(n, dtype=bool)

    for i in entry_idx:
        entry_high = high[i]
        exit_pos = i + hold_bars
        exit_pos = min(exit_pos, n - 1)

        exit_fired = False
        for j in range(i + 1, min(i + hold_bars, n - 1) + 1):
            if close[j] > entry_high:
                exits[j] = True
                exit_fired = True
                break
        if not exit_fired and exit_pos > i:
            exits[exit_pos] = True

    exits = pd.Series(exits, index=df.index)

    return entries, exits