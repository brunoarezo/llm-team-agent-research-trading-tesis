import pandas as pd
import numpy as np

PARAM_SPACE = {
    "nr_window": (5, 30, "int"),
    "ref_window": (40, 300, "int"),
    "contraction_pct": (0.05, 0.45, "float"),
    "max_hold": (10, 150, "int"),
}


def indicators(df, nr_window, ref_window, contraction_pct, max_hold):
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

    atr_short = tr.rolling(nr_window, min_periods=nr_window).mean()
    atr_quantile = atr_short.rolling(ref_window, min_periods=ref_window).quantile(
        contraction_pct
    )
    compression = (atr_short <= atr_quantile).astype(float)

    breakout_high = high.rolling(nr_window, min_periods=nr_window).max().shift(1)
    breakout_low = low.rolling(nr_window, min_periods=nr_window).min().shift(1)

    out = pd.DataFrame(index=df.index)
    out["atr_short"] = atr_short
    out["atr_quantile"] = atr_quantile
    out["compression"] = compression
    out["breakout_high"] = breakout_high
    out["breakout_low"] = breakout_low
    return out


def generate_signals(df, nr_window, ref_window, contraction_pct, max_hold):
    ind = indicators(df, nr_window, ref_window, contraction_pct, max_hold)
    close = df["close"]

    compression = ind["compression"].fillna(0).astype(bool)
    compression_prev = compression.shift(1).fillna(False)

    breakout_up = (close > ind["breakout_high"]).fillna(False)
    breakout_down = (close < ind["breakout_low"]).fillna(False)

    raw_entry = (compression_prev & breakout_up).fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    raw_entry_arr = raw_entry.to_numpy()
    breakout_down_arr = breakout_down.to_numpy()
    compression_arr = compression.to_numpy()

    in_position = False
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            exit_signal = (
                breakout_down_arr[i]
                or bars_held >= max_hold
                or compression_arr[i]
            )
            if exit_signal:
                exits[i] = True
                in_position = False
                bars_held = 0
        else:
            if raw_entry_arr[i]:
                entries[i] = True
                in_position = True
                bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits