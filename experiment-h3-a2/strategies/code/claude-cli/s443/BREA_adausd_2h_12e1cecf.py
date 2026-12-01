import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (10, 70, "int"),
    "dry_spell": (10, 90, "int"),
    "exit_lookback": (5, 30, "int"),
    "range_mult": (0.5, 2.5, "float"),
}


def indicators(df, lookback, dry_spell, exit_lookback, range_mult):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prior_high_max = high.rolling(window=lookback, min_periods=lookback).max().shift(1)
    prior_low_min = low.rolling(window=exit_lookback, min_periods=exit_lookback).min().shift(1)

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=lookback, min_periods=lookback).mean()

    bar_range = high - low

    new_high_flag = (close > prior_high_max).astype(float)
    had_new_high_in_dry_spell = (
        new_high_flag.rolling(window=dry_spell, min_periods=dry_spell).sum().shift(1)
    )

    out = pd.DataFrame(index=df.index)
    out["prior_high_max"] = prior_high_max
    out["prior_low_min"] = prior_low_min
    out["atr"] = atr
    out["bar_range"] = bar_range
    out["range_threshold"] = atr * range_mult
    out["new_high_flag"] = new_high_flag
    out["had_new_high_in_dry_spell"] = had_new_high_in_dry_spell

    return out


def generate_signals(df, lookback, dry_spell, exit_lookback, range_mult):
    ind = indicators(df, lookback, dry_spell, exit_lookback, range_mult)

    close = df["close"]

    is_new_high = close > ind["prior_high_max"]
    is_dry_spell_over = ind["had_new_high_in_dry_spell"] == 0
    is_strong_range = ind["bar_range"] >= ind["range_threshold"]

    entries = is_new_high & is_dry_spell_over & is_strong_range
    entries = entries.fillna(False)

    exits = close < ind["prior_low_min"]
    exits = exits.fillna(False)

    return entries, exits