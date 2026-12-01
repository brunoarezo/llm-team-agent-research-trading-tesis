import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (20, 90, "int"),
    "exit_n": (5, 40, "int"),
    "atr_n": (7, 30, "int"),
    "atr_ma_mult": (2, 6, "int"),
    "max_hold": (10, 80, "int"),
}


def indicators(df, donchian_n, exit_n, atr_n, atr_ma_mult, max_hold):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    entry_channel_high = high.shift(1).rolling(donchian_n).max()
    exit_channel_low = low.shift(1).rolling(exit_n).min()

    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(atr_n).mean()
    atr_ma_window = atr_n * atr_ma_mult
    atr_avg = atr.rolling(atr_ma_window).mean()

    out = pd.DataFrame(index=df.index)
    out["entry_channel_high"] = entry_channel_high
    out["exit_channel_low"] = exit_channel_low
    out["atr"] = atr
    out["atr_avg"] = atr_avg
    out["expansion"] = atr - atr_avg
    return out


def generate_signals(df, donchian_n, exit_n, atr_n, atr_ma_mult, max_hold):
    ind = indicators(df, donchian_n, exit_n, atr_n, atr_ma_mult, max_hold)
    close = df["close"]

    breakout = close > ind["entry_channel_high"]
    expansion_ok = ind["atr"] > ind["atr_avg"]

    entries = (breakout & expansion_ok).fillna(False)

    exit_breakdown = (close < ind["exit_channel_low"]).fillna(False)

    entries_np = entries.to_numpy()
    exit_breakdown_np = exit_breakdown.to_numpy()
    n = len(df)
    exits_np = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            if exit_breakdown_np[i] or bars_held >= max_hold:
                exits_np[i] = True
                in_position = False
                bars_held = 0

        if not in_position and entries_np[i]:
            in_position = True
            bars_held = 0

    exits = pd.Series(exits_np, index=df.index)

    return entries, exits