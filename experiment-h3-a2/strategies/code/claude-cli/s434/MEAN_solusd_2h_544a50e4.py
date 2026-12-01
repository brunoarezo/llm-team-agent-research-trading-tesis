import pandas as pd
import numpy as np

PARAM_SPACE = {
    "drop_bars": (2, 6, "int"),
    "drop_atr_mult": (1.0, 3.0, "float"),
    "atr_window": (10, 50, "int"),
    "exit_bars": (4, 12, "int"),
}


def indicators(df, drop_bars, drop_atr_mult, atr_window, exit_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(window=atr_window, min_periods=atr_window).mean()
    atr_pct = atr / close.replace(0, np.nan)

    cum_return = close / close.shift(drop_bars) - 1.0

    drop_threshold = -drop_atr_mult * atr_pct

    bar_range = (high - low).replace(0, np.nan)
    close_position = (close - low) / bar_range

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_pct"] = atr_pct
    out["cum_return"] = cum_return
    out["drop_threshold"] = drop_threshold
    out["close_position"] = close_position

    return out


def generate_signals(df, drop_bars, drop_atr_mult, atr_window, exit_bars):
    ind = indicators(df, drop_bars, drop_atr_mult, atr_window, exit_bars)

    cascade_drop = ind["cum_return"] < ind["drop_threshold"]
    lower_third = ind["close_position"] < (1.0 / 3.0)

    raw_signal = cascade_drop & lower_third
    raw_signal = raw_signal.fillna(False)

    valid = ind["atr_pct"].notna() & ind["cum_return"].notna() & ind["close_position"].notna()
    raw_signal = raw_signal & valid

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    high = df["high"]
    close = df["close"]

    in_position = False
    entry_idx = -1
    entry_bar_high = np.nan

    signal_vals = raw_signal.values
    high_vals = high.values
    close_vals = close.values

    for i in range(n):
        if not in_position:
            if i > 0 and signal_vals[i - 1]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_bar_high = high_vals[i]
        else:
            bars_since_entry = i - entry_idx
            exit_now = False
            if not np.isnan(entry_bar_high) and close_vals[i] > entry_bar_high:
                exit_now = True
            if bars_since_entry >= exit_bars:
                exit_now = True
            if exit_now:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_bar_high = np.nan

    return entries, exits