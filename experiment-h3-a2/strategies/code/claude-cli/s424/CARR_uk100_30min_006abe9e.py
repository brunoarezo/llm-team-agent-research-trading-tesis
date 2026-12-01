import numpy as np
import pandas as pd

PARAM_SPACE = {
    "tr_fast": (5, 20, "int"),
    "tr_slow": (40, 200, "int"),
    "compress": (0.5, 0.95, "float"),
    "dip_window": (2, 10, "int"),
    "hold_bars": (5, 40, "int"),
}


def indicators(df, tr_fast, tr_slow, compress, dip_window, hold_bars):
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

    atr_fast = tr.rolling(tr_fast, min_periods=tr_fast).mean()
    atr_slow = tr.rolling(tr_slow, min_periods=tr_slow).mean()
    ratio = atr_fast / atr_slow

    sma_slow = close.rolling(tr_slow, min_periods=tr_slow).mean()

    close_lag = close.shift(dip_window)
    dip_amount = close_lag - close

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["atr_fast"] = atr_fast
    out["atr_slow"] = atr_slow
    out["compress_ratio"] = ratio
    out["sma_slow"] = sma_slow
    out["dip_amount"] = dip_amount
    return out


def generate_signals(df, tr_fast, tr_slow, compress, dip_window, hold_bars):
    ind = indicators(df, tr_fast, tr_slow, compress, dip_window, hold_bars)
    close = df["close"]

    is_compressed = ind["compress_ratio"] < compress
    has_dipped = close < close.shift(dip_window)
    dip_not_breakout = ind["dip_amount"] < ind["atr_slow"]
    structure_intact = close > ind["sma_slow"]

    raw_entry = is_compressed & has_dipped & dip_not_breakout & structure_intact
    raw_entry = raw_entry.fillna(False)

    tr_spike = ind["tr"] > (2.0 * ind["atr_slow"])
    below_sma = close < ind["sma_slow"]
    tr_spike = tr_spike.fillna(False)
    below_sma = below_sma.fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    raw_entry_arr = raw_entry.to_numpy()
    tr_spike_arr = tr_spike.to_numpy()
    below_sma_arr = below_sma.to_numpy()

    in_position = False
    entry_idx = -1

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            should_exit = (
                bars_held >= hold_bars
                or tr_spike_arr[i]
                or below_sma_arr[i]
            )
            if should_exit:
                exits[i] = True
                in_position = False
                entry_idx = -1
                continue

        if (not in_position) and raw_entry_arr[i]:
            entries[i] = True
            in_position = True
            entry_idx = i

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits