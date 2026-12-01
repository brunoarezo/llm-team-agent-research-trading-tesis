import pandas as pd
import numpy as np

PARAM_SPACE = {
    "gap_pct": (0.2, 1.2, "float"),
    "hold_bars": (1, 4, "int"),
    "sma_len": (0, 150, "int"),
}


def indicators(df, gap_pct, hold_bars, sma_len):
    close = df["close"]
    open_ = df["open"]

    prev_close = close.shift(1)

    gap_down_pct = (prev_close - open_) / prev_close * 100.0

    if sma_len and sma_len > 0:
        sma = close.rolling(sma_len, min_periods=sma_len).mean()
    else:
        sma = pd.Series(np.nan, index=df.index)

    gap_still_open = close < prev_close

    out = pd.DataFrame(
        {
            "prev_close": prev_close,
            "gap_down_pct": gap_down_pct,
            "sma": sma,
            "gap_still_open": gap_still_open.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, gap_pct, hold_bars, sma_len):
    close = df["close"]
    open_ = df["open"]
    ind = indicators(df, gap_pct, hold_bars, sma_len)

    prev_close = ind["prev_close"]
    gap_down_pct = ind["gap_down_pct"]
    sma = ind["sma"]

    gap_condition = gap_down_pct >= gap_pct
    gap_still_open = close < prev_close

    if sma_len and sma_len > 0:
        trend_filter = close > sma
    else:
        trend_filter = pd.Series(True, index=df.index)

    valid = prev_close.notna()
    if sma_len and sma_len > 0:
        valid = valid & sma.notna()

    entries_raw = gap_condition & gap_still_open & trend_filter & valid

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    n = len(df)
    in_position = False
    entry_idx = -1
    entry_prev_close = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            recovered = close.iloc[i] >= entry_prev_close
            timed_out = bars_held >= hold_bars
            if recovered or timed_out:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_prev_close = np.nan
                continue

        if not in_position and entries_raw.iloc[i]:
            entries.iloc[i] = True
            in_position = True
            entry_idx = i
            entry_prev_close = prev_close.iloc[i]

    if in_position and n > 0:
        exits.iloc[n - 1] = True

    return entries, exits