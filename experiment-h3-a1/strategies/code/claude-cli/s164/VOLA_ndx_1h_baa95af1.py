import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "squeeze_lb": (10, 60, "int"),
    "squeeze_ratio": (0.5, 0.95, "float"),
    "comp_bars": (3, 20, "int"),
    "exit_atr": (1.0, 5.0, "float"),
}


def _atr(df, atr_n):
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
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()
    return atr


def indicators(df, atr_n, squeeze_lb, squeeze_ratio, comp_bars, exit_atr):
    atr = _atr(df, atr_n)
    atr_ma = atr.rolling(window=squeeze_lb, min_periods=squeeze_lb).mean()
    atr_ratio = atr / atr_ma

    is_squeeze = atr_ratio < squeeze_ratio
    squeeze_count = is_squeeze.rolling(window=comp_bars, min_periods=comp_bars).sum()
    squeeze_active = squeeze_count >= comp_bars

    close = df["close"]
    channel_high = close.rolling(window=comp_bars, min_periods=comp_bars).max()
    channel_low = close.rolling(window=comp_bars, min_periods=comp_bars).min()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_ma"] = atr_ma
    out["atr_ratio"] = atr_ratio
    out["squeeze_active"] = squeeze_active.astype(float)
    out["channel_high"] = channel_high
    out["channel_low"] = channel_low
    return out


def generate_signals(df, atr_n, squeeze_lb, squeeze_ratio, comp_bars, exit_atr):
    ind = indicators(df, atr_n, squeeze_lb, squeeze_ratio, comp_bars, exit_atr)
    close = df["close"]
    atr = ind["atr"]

    squeeze_active = ind["squeeze_active"].fillna(0).astype(bool)
    squeeze_active_prev = squeeze_active.shift(1).fillna(False)

    channel_high = ind["channel_high"]
    channel_high_prev = channel_high.shift(1)

    breakout = close > channel_high_prev
    raw_entries = breakout & squeeze_active_prev & channel_high_prev.notna()

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    highest_since_entry = np.nan

    close_vals = close.values
    atr_vals = atr.values
    raw_entries_vals = raw_entries.values

    for i in range(n):
        if not in_position:
            if raw_entries_vals[i]:
                in_position = True
                entry_idx = i
                highest_since_entry = close_vals[i]
                entries.iloc[i] = True
        else:
            if close_vals[i] > highest_since_entry:
                highest_since_entry = close_vals[i]

            current_atr = atr_vals[i]
            trailing_stop_hit = (
                not np.isnan(current_atr)
                and close_vals[i] < (highest_since_entry - exit_atr * current_atr)
            )
            bars_held = i - entry_idx
            time_stop_hit = bars_held >= 60

            if trailing_stop_hit or time_stop_hit:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                highest_since_entry = np.nan

    return entries, exits