import pandas as pd
import numpy as np

PARAM_SPACE = {
    "range_bars": (15, 100, "int"),
    "comp_q": (0.15, 0.55, "float"),
    "atr_bars": (10, 55, "int"),
    "trail_atr": (1.2, 4.5, "float"),
}


def indicators(df, range_bars, comp_q, atr_bars, trail_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_high = high.shift(1)
    prev_low = low.shift(1)
    prev_close = close.shift(1)

    hh = prev_high.rolling(window=range_bars, min_periods=range_bars).max()
    ll = prev_low.rolling(window=range_bars, min_periods=range_bars).min()
    width = (hh - ll) / close

    comp_threshold = width.rolling(window=500, min_periods=range_bars).quantile(comp_q)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_bars, min_periods=atr_bars).mean()

    out = pd.DataFrame(index=df.index)
    out["hh"] = hh
    out["ll"] = ll
    out["width"] = width
    out["comp_threshold"] = comp_threshold
    out["atr"] = atr
    out["is_compressed"] = width < comp_threshold
    out["breakout_level"] = hh
    return out


def generate_signals(df, range_bars, comp_q, atr_bars, trail_atr):
    close = df["close"]
    ind = indicators(df, range_bars, comp_q, atr_bars, trail_atr)

    hh = ind["hh"]
    atr = ind["atr"]
    is_compressed = ind["is_compressed"]

    valid = hh.notna() & atr.notna() & is_compressed.notna()
    breakout = valid & is_compressed & (close > hh)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    max_close_since_entry = -np.inf
    stop_level = -np.inf

    close_vals = close.values
    atr_vals = atr.values
    breakout_vals = breakout.values
    n = len(df)

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        c = close_vals[i]
        a = atr_vals[i]

        if in_position:
            if c > max_close_since_entry:
                max_close_since_entry = c
                if not np.isnan(a):
                    candidate_stop = max_close_since_entry - trail_atr * a
                    if candidate_stop > stop_level:
                        stop_level = candidate_stop

            if c < stop_level:
                exits_arr[i] = True
                in_position = False
                max_close_since_entry = -np.inf
                stop_level = -np.inf
            continue

        if breakout_vals[i] and not np.isnan(a):
            entries_arr[i] = True
            in_position = True
            max_close_since_entry = c
            stop_level = c - trail_atr * a

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits