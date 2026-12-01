import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n": (10, 40, "int"),
    "d": (1.0, 4.0, "float"),
    "stop_atr": (1.0, 4.0, "float"),
    "max_bars": (5, 60, "int"),
}


def indicators(df, n, d, stop_atr, max_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma = close.rolling(n).mean()

    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(n).mean()

    dist_atr = (sma - close) / atr

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["atr"] = atr
    out["dist_atr"] = dist_atr
    out["bullish_bar"] = close > df["open"]
    return out


def generate_signals(df, n, d, stop_atr, max_bars):
    ind = indicators(df, n, d, stop_atr, max_bars)
    close = df["close"]
    sma = ind["sma"]
    atr = ind["atr"]
    dist_atr = ind["dist_atr"]
    bullish_bar = ind["bullish_bar"]

    valid = sma.notna() & atr.notna() & (atr > 0)

    raw_entry = valid & (dist_atr > d) & bullish_bar

    n_bars = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_price = np.nan

    close_vals = close.values
    sma_vals = sma.values
    atr_vals = atr.values
    raw_entry_vals = raw_entry.values

    for i in range(n_bars):
        if in_position:
            bars_held = i - entry_idx
            price = close_vals[i]
            hit_target = (not np.isnan(sma_vals[i])) and price >= sma_vals[i]
            hit_stop = (not np.isnan(atr_vals[i])) and (
                price <= entry_price - stop_atr * atr_vals[i]
            )
            timed_out = bars_held >= max_bars

            if hit_target or hit_stop or timed_out:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
        else:
            if raw_entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_price = close_vals[i]

    return entries, exits