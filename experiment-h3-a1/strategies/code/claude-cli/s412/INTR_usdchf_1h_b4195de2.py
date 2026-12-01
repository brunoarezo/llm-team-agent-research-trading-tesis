import pandas as pd
import numpy as np

PARAM_SPACE = {
    "block_start": (4, 15, "int"),
    "block_len": (2, 8, "int"),
    "trend_win": (10, 150, "int"),
    "stop_pct": (0.002, 0.01, "float"),
}


def indicators(df, block_start, block_len, trend_win, stop_pct):
    close = df["close"]
    hours = df.index.hour
    weekday = df.index.weekday

    is_block_start = (hours == block_start) & (weekday < 5)

    trend_ok = close > close.shift(trend_win)

    out = pd.DataFrame(index=df.index)
    out["hour"] = hours
    out["weekday"] = weekday
    out["is_block_start"] = is_block_start.astype(int)
    out["trend_ref"] = close.shift(trend_win)
    out["trend_ok"] = trend_ok.astype(int)
    out["stop_level"] = close * (1 - stop_pct)
    return out


def generate_signals(df, block_start, block_len, trend_win, stop_pct):
    close = df["close"]
    hours = df.index.hour
    weekday = df.index.weekday

    is_block_start = (hours == block_start) & (weekday < 5)
    trend_ok = close > close.shift(trend_win)

    entries = (is_block_start & trend_ok).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.values)
    entry_price = close.values

    for i in entry_idx:
        price_in = entry_price[i]
        stop_price = price_in * (1 - stop_pct)
        end_i = min(i + block_len, n - 1)

        exit_i = end_i
        # scan bars after entry for early stop hit (no lookahead: only uses
        # bars between entry and end, each already closed by the time we
        # would act on it)
        for j in range(i + 1, end_i + 1):
            if close.values[j] <= stop_price:
                exit_i = j
                break

        exits.iloc[exit_i] = True

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits