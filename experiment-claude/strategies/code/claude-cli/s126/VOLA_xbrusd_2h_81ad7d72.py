import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "comp_ratio": (0.5, 0.95, "float"),
    "comp_hold": (2, 8, "int"),
    "rango_n": (10, 60, "int"),
    "hold_max": (5, 60, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, atr_n, comp_ratio, comp_hold, rango_n, hold_max):
    tr = _true_range(df)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    atr_avg = atr.rolling(5 * atr_n, min_periods=5 * atr_n).mean()

    is_compressed = atr < (comp_ratio * atr_avg)
    compressed_streak = is_compressed.rolling(comp_hold, min_periods=comp_hold).sum() >= comp_hold

    prior_high = df["high"].shift(1).rolling(rango_n, min_periods=rango_n).max()
    prior_low = df["low"].shift(1).rolling(rango_n, min_periods=rango_n).min()

    breakout_level = df["close"] > prior_high
    bar_range = (df["high"] - df["low"]).replace(0.0, np.nan)
    upper_third = df["close"] > (df["low"] + 0.66 * bar_range)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_avg"] = atr_avg
    out["is_compressed"] = is_compressed.astype(float)
    out["compressed_streak"] = compressed_streak.astype(float)
    out["prior_high"] = prior_high
    out["prior_low"] = prior_low
    out["breakout_level"] = breakout_level.astype(float)
    out["upper_third"] = upper_third.astype(float)
    return out


def generate_signals(df, atr_n, comp_ratio, comp_hold, rango_n, hold_max):
    ind = indicators(df, atr_n, comp_ratio, comp_hold, rango_n, hold_max)

    compressed_streak = ind["compressed_streak"].astype(bool)
    breakout_level = ind["breakout_level"].astype(bool)
    upper_third = ind["upper_third"].astype(bool)

    entries = (compressed_streak & breakout_level & upper_third).fillna(False)
    entries = entries.reindex(df.index, fill_value=False).astype(bool).copy()

    prior_low = ind["prior_low"]
    exit_channel = (df["close"] < prior_low).fillna(False)
    exit_channel = exit_channel.reindex(df.index, fill_value=False).astype(bool)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0
    entry_vals = entries.to_numpy()
    exit_channel_vals = exit_channel.to_numpy()
    exits_vals = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_held += 1
            if exit_channel_vals[i] or bars_held >= hold_max:
                exits_vals[i] = True
                in_position = False
                bars_held = 0
                continue

        if not in_position and entry_vals[i]:
            in_position = True
            bars_held = 0

    exits = pd.Series(exits_vals, index=df.index)

    return entries, exits