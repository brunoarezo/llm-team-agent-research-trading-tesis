import pandas as pd
import numpy as np

PARAM_SPACE = {
    "rv_fast_len": (4, 12, "int"),
    "rv_slow_len": (40, 110, "int"),
    "spike_mult": (1.8, 3.0, "float"),
    "exit_mult": (0.8, 1.5, "float"),
    "max_bars": (6, 26, "int"),
}


def indicators(df, rv_fast_len, rv_slow_len, spike_mult, exit_mult, max_bars):
    close = df["close"]
    low = df["low"]
    high = df["high"]

    log_ret = np.log(close / close.shift(1))

    rv_fast = log_ret.rolling(rv_fast_len).std()
    rv_slow = log_ret.rolling(rv_slow_len).std()

    rv_ratio = rv_fast / rv_slow

    session_bars = rv_slow_len
    prior_min_low = low.shift(1).rolling(session_bars).min()

    no_structural_break = low > prior_min_low

    bar_range = (high - low).replace(0, np.nan)
    close_position = (close - low) / bar_range

    spike_cond = rv_fast > (spike_mult * rv_slow)
    exit_cond = rv_fast < (exit_mult * rv_slow)

    out = pd.DataFrame(index=df.index)
    out["rv_fast"] = rv_fast
    out["rv_slow"] = rv_slow
    out["rv_ratio"] = rv_ratio
    out["prior_min_low"] = prior_min_low
    out["no_structural_break"] = no_structural_break.astype(float)
    out["close_position"] = close_position
    out["spike_cond"] = spike_cond.astype(float)
    out["exit_cond"] = exit_cond.astype(float)

    return out


def generate_signals(df, rv_fast_len, rv_slow_len, spike_mult, exit_mult, max_bars):
    ind = indicators(df, rv_fast_len, rv_slow_len, spike_mult, exit_mult, max_bars)

    valid = ~(ind["rv_fast"].isna() | ind["rv_slow"].isna() | ind["prior_min_low"].isna() | ind["close_position"].isna())

    upper_half = ind["close_position"] >= 0.5

    entry_cond = (
        (ind["spike_cond"] > 0.5)
        & (ind["no_structural_break"] > 0.5)
        & upper_half
        & valid
    )

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    entry_vals = entry_cond.values
    exit_vals = (ind["exit_cond"] > 0.5).values

    for i in range(n):
        if not in_position:
            if entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            if exit_vals[i] or bars_in_trade >= max_bars:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0

    return entries, exits