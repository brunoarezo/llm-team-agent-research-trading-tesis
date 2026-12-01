import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_long": (40, 200, "int"),
    "pullback_bars": (2, 8, "int"),
    "hold_bars": (8, 48, "int"),
}


def indicators(df, ma_long, pullback_bars, hold_bars):
    close = df["close"]

    ma = close.rolling(window=ma_long, min_periods=ma_long).mean()
    pullback_return = close.pct_change(periods=pullback_bars)
    above_ma = close > ma

    out = pd.DataFrame(index=df.index)
    out["ma_long"] = ma
    out["pullback_return"] = pullback_return
    out["above_ma"] = above_ma.astype(float)

    return out


def generate_signals(df, ma_long, pullback_bars, hold_bars):
    close = df["close"]

    ma = close.rolling(window=ma_long, min_periods=ma_long).mean()
    pullback_return = close.pct_change(periods=pullback_bars)
    above_ma = close > ma
    below_ma = close < ma

    entries = above_ma & (pullback_return < 0)
    entries = entries.fillna(False)

    exits = below_ma.fillna(False).copy()

    n = len(df)
    in_position = False
    bars_in_trade = 0
    entries_arr = entries.to_numpy()
    exits_arr = exits.to_numpy()
    final_entries = np.zeros(n, dtype=bool)
    final_exits = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entries_arr[i]:
                final_entries[i] = True
                in_position = True
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            if exits_arr[i] or bars_in_trade >= hold_bars:
                final_exits[i] = True
                in_position = False
                bars_in_trade = 0

    final_entries = pd.Series(final_entries, index=df.index)
    final_exits = pd.Series(final_exits, index=df.index)

    return final_entries, final_exits