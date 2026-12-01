import pandas as pd
import numpy as np

PARAM_SPACE = {
    "breakout_lookback_bars": (5, 40, "int"),
    "volume_mult": (0.5, 3.0, "float"),
    "hold_bars": (2, 20, "int"),
    "give_back_pct": (0.0, 1.0, "float"),
}


def indicators(df, breakout_lookback_bars, volume_mult, hold_bars, give_back_pct):
    prior_high = df["high"].shift(1).rolling(
        window=breakout_lookback_bars, min_periods=breakout_lookback_bars
    ).max()

    vol_median = df["volume"].rolling(window=50, min_periods=50).median()
    vol_ratio = df["volume"] / vol_median

    breakout_level = prior_high
    exit_level = breakout_level * (1.0 - give_back_pct / 100.0)

    out = pd.DataFrame(index=df.index)
    out["prior_high"] = prior_high
    out["vol_median"] = vol_median
    out["vol_ratio"] = vol_ratio
    out["breakout_level"] = breakout_level
    out["exit_level"] = exit_level
    return out


def generate_signals(df, breakout_lookback_bars, volume_mult, hold_bars, give_back_pct):
    ind = indicators(df, breakout_lookback_bars, volume_mult, hold_bars, give_back_pct)

    close = df["close"]

    raw_entry = (close > ind["prior_high"]) & (ind["vol_ratio"] > volume_mult)
    raw_entry = raw_entry.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0
    exit_level_at_entry = np.nan

    raw_entry_vals = raw_entry.values
    close_vals = close.values
    exit_level_vals = ind["exit_level"].values

    for i in range(n):
        if not in_position:
            if raw_entry_vals[i]:
                in_position = True
                bars_held = 0
                exit_level_at_entry = exit_level_vals[i]
                entries.iloc[i] = True
        else:
            bars_held += 1
            price_exit = (
                not np.isnan(exit_level_at_entry)
                and close_vals[i] < exit_level_at_entry
            )
            time_exit = bars_held >= hold_bars
            if price_exit or time_exit:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0
                exit_level_at_entry = np.nan

    return entries, exits