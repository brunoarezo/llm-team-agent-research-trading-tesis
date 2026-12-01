import pandas as pd
import numpy as np

PARAM_SPACE = {
    "drop_atr": (1.0, 3.5, "float"),
    "close_pct_range": (0.10, 0.40, "float"),
    "hold_bars": (2, 8, "int"),
    "atr_window": (10, 50, "int"),
}


def indicators(df, drop_atr, close_pct_range, hold_bars, atr_window):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)

    atr = tr.rolling(window=atr_window, min_periods=atr_window).mean()
    atr_prev = atr.shift(1)

    bar_return = close - close.shift(1)
    bar_range = (high - low).replace(0, np.nan)
    close_pos_in_range = (close - low) / bar_range

    midpoint = (high + low) / 2.0

    out = pd.DataFrame(index=df.index)
    out["atr_prev"] = atr_prev
    out["bar_return"] = bar_return
    out["bar_range"] = bar_range
    out["close_pos_in_range"] = close_pos_in_range
    out["midpoint"] = midpoint
    out["drop_threshold"] = -drop_atr * atr_prev
    return out


def generate_signals(df, drop_atr, close_pct_range, hold_bars, atr_window):
    ind = indicators(df, drop_atr, close_pct_range, hold_bars, atr_window)
    close = df["close"]

    capitulation = (
        (ind["bar_return"] < ind["drop_threshold"])
        & (ind["close_pos_in_range"] <= close_pct_range)
        & ind["atr_prev"].notna()
        & ind["bar_range"].notna()
    )

    entries = capitulation.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    midpoint_vals = ind["midpoint"].to_numpy()
    close_vals = close.to_numpy()

    for i in entry_idx:
        entry_mid = midpoint_vals[i]
        if np.isnan(entry_mid):
            continue
        exit_pos = min(i + hold_bars, n - 1)
        found = False
        for j in range(i + 1, min(i + hold_bars, n - 1) + 1):
            if close_vals[j] > entry_mid:
                exit_pos = j
                found = True
                break
        if not found:
            exit_pos = min(i + hold_bars, n - 1)
        exits.iloc[exit_pos] = True

    return entries, exits