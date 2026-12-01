import pandas as pd
import numpy as np

PARAM_SPACE = {
    "down_n": (2, 5, "int"),
    "ma_fast": (5, 30, "int"),
    "ma_slow": (30, 120, "int"),
    "max_hold": (3, 20, "int"),
}


def indicators(df, down_n, ma_fast, ma_slow, max_hold):
    close = df["close"]
    open_ = df["open"]

    ma_fast_line = close.rolling(ma_fast).mean()
    ma_slow_line = close.rolling(ma_slow).mean()

    bearish_bar = (close < open_).astype(int)
    down_streak = bearish_bar.rolling(down_n).sum()
    all_down = (down_streak == down_n).astype(int)

    below_fast = (close < ma_fast_line).astype(int)
    above_slow = (close > ma_slow_line).astype(int)

    out = pd.DataFrame(index=df.index)
    out["ma_fast"] = ma_fast_line
    out["ma_slow"] = ma_slow_line
    out["down_streak"] = down_streak
    out["all_down"] = all_down
    out["below_fast"] = below_fast
    out["above_slow"] = above_slow

    return out


def generate_signals(df, down_n, ma_fast, ma_slow, max_hold):
    ind = indicators(df, down_n, ma_fast, ma_slow, max_hold)

    close = df["close"]

    entry_cond = (
        (ind["all_down"] == 1)
        & (ind["below_fast"] == 1)
        & (ind["above_slow"] == 1)
    ).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    entry_vals = entry_cond.values
    close_vals = close.values
    ma_fast_vals = ind["ma_fast"].values

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            cross_up = (
                not np.isnan(ma_fast_vals[i])
                and close_vals[i] > ma_fast_vals[i]
            )
            if cross_up or bars_in_trade >= max_hold:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0
        else:
            if entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_trade = 0

    return entries, exits