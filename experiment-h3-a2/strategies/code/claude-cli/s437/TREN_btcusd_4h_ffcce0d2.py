import pandas as pd
import numpy as np

PARAM_SPACE = {
    "mom_len": (10, 80, "int"),
    "min_hold": (1, 5, "int"),
    "stop_atr_mult": (2.0, 6.0, "float"),
    "atr_len": (14, 30, "int"),
}


def indicators(df, mom_len, min_hold, stop_atr_mult, atr_len):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    momentum = close - close.shift(mom_len)
    sma_mom = close.rolling(window=mom_len, min_periods=mom_len).mean()

    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_len, min_periods=atr_len).mean()

    out = pd.DataFrame(index=df.index)
    out["momentum"] = momentum
    out["sma_mom"] = sma_mom
    out["atr"] = atr
    out["trend_up"] = (close > close.shift(mom_len)) & (close > sma_mom)
    return out


def generate_signals(df, mom_len, min_hold, stop_atr_mult, atr_len):
    close = df["close"]
    ind = indicators(df, mom_len, min_hold, stop_atr_mult, atr_len)
    trend_up = ind["trend_up"]
    atr = ind["atr"]

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_vals = close.values
    trend_vals = trend_up.values
    atr_vals = atr.values

    in_position = False
    entry_price = np.nan
    entry_stop_level = np.nan
    bars_in_trade = 0
    pending_entry = False

    for t in range(n):
        # Process pending entry at the open of this bar (signaled on previous close)
        if pending_entry and not in_position:
            in_position = True
            entry_price = close_vals[t]
            entry_atr = atr_vals[t - 1] if t > 0 else np.nan
            if np.isnan(entry_atr):
                entry_stop_level = -np.inf
            else:
                entry_stop_level = entry_price - stop_atr_mult * entry_atr
            bars_in_trade = 0
            entries[t] = True
            pending_entry = False
        elif not in_position:
            bars_in_trade = 0

        if in_position:
            bars_in_trade += 1
            c = close_vals[t]
            first_profitable_close = (bars_in_trade >= min_hold) and (c > entry_price)
            disaster_stop = c < entry_stop_level

            if entries[t]:
                # Can't exit on the same bar we just entered unless it already
                # satisfies the exit condition on a later check; evaluate normally.
                pass

            if first_profitable_close or disaster_stop:
                exits[t] = True
                in_position = False
                entry_price = np.nan
                entry_stop_level = np.nan
                bars_in_trade = 0

        # Decide whether to signal an entry for the NEXT bar's open, based on
        # this bar's closed data (no lookahead).
        if (not in_position) and (not pending_entry):
            if t >= mom_len and bool(trend_vals[t]):
                pending_entry = True
        elif in_position:
            pending_entry = False

    return (
        pd.Series(entries, index=df.index),
        pd.Series(exits, index=df.index),
    )