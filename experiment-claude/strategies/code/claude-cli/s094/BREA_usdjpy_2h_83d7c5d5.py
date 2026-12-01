import pandas as pd
import numpy as np

PARAM_SPACE = {
    "break_n": (40, 150, "int"),
    "vol_mult": (1.1, 2.5, "float"),
    "vol_n": (10, 60, "int"),
    "exit_n": (10, 60, "int"),
    "trail_atr": (2.0, 8.0, "float"),
}


def indicators(df, break_n, vol_mult, vol_n, exit_n, trail_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr24 = tr.rolling(24, min_periods=24).mean()

    breakout_level = high.shift(1).rolling(break_n, min_periods=break_n).max()
    exit_level = low.shift(1).rolling(exit_n, min_periods=exit_n).min()

    vol_avg = volume.shift(1).rolling(vol_n, min_periods=vol_n).mean()
    vol_ratio = volume / vol_avg

    out = pd.DataFrame(index=df.index)
    out["breakout_level"] = breakout_level
    out["exit_level"] = exit_level
    out["vol_ratio"] = vol_ratio
    out["vol_avg"] = vol_avg
    out["atr24"] = atr24
    out["close"] = close
    return out


def generate_signals(df, break_n, vol_mult, vol_n, exit_n, trail_atr):
    ind = indicators(df, break_n, vol_mult, vol_n, exit_n, trail_atr)
    close = df["close"]

    valid = ind["breakout_level"].notna() & ind["vol_avg"].notna()
    entries = (
        (close > ind["breakout_level"])
        & (ind["vol_ratio"] > vol_mult)
        & valid
    ).fillna(False)

    exit_channel = (close < ind["exit_level"]) & ind["exit_level"].notna()

    n = len(df)
    exits = pd.Series(False, index=df.index)
    in_position = False
    entry_idx = -1
    highest_close = -np.inf
    atr_vals = ind["atr24"].values
    close_vals = close.values
    exit_channel_vals = exit_channel.values
    entries_vals = entries.values

    for i in range(n):
        if in_position:
            if close_vals[i] > highest_close:
                highest_close = close_vals[i]

            atr_i = atr_vals[i]
            trail_stop_hit = (
                not np.isnan(atr_i)
                and (highest_close - close_vals[i]) >= trail_atr * atr_i
            )

            if exit_channel_vals[i] or trail_stop_hit:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                highest_close = -np.inf
        else:
            if entries_vals[i]:
                in_position = True
                entry_idx = i
                highest_close = close_vals[i]

    return entries, exits