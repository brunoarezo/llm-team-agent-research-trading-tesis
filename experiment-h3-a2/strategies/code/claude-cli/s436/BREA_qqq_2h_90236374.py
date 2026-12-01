import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback_bars": (8, 40, "int"),
    "cooldown_bars": (0, 10, "int"),
    "max_hold_bars": (4, 30, "int"),
    "close_loc_min": (0.4, 0.85, "float"),
}


def indicators(df, lookback_bars, cooldown_bars, max_hold_bars, close_loc_min):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Máximo de las últimas lookback_bars barras EXCLUYENDO la actual
    prior_high = high.shift(1).rolling(window=lookback_bars, min_periods=lookback_bars).max()

    rng = (high - low).replace(0, np.nan)
    close_loc = (close - low) / rng
    close_loc = close_loc.fillna(0.0)

    breakout_level = prior_high
    breakout_dist = close - prior_high

    out = pd.DataFrame(index=df.index)
    out["prior_high"] = prior_high
    out["close_loc"] = close_loc
    out["breakout_dist"] = breakout_dist
    return out


def generate_signals(df, lookback_bars, cooldown_bars, max_hold_bars, close_loc_min):
    close = df["close"]
    low = df["low"]
    high = df["high"]
    n = len(df)

    ind = indicators(df, lookback_bars, cooldown_bars, max_hold_bars, close_loc_min)
    prior_high = ind["prior_high"]
    close_loc = ind["close_loc"]

    breakout_cond = (close > prior_high) & (close_loc > close_loc_min) & prior_high.notna()

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.to_numpy()
    low_vals = low.to_numpy()
    breakout_vals = breakout_cond.to_numpy()

    in_position = False
    entry_idx = -1
    entry_low = np.nan
    last_entry_idx = -10**9

    for i in range(n):
        if in_position:
            bars_since_entry = i - entry_idx
            structure_break = close_vals[i] < entry_low
            time_expired = bars_since_entry >= max_hold_bars
            if structure_break or time_expired:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_low = np.nan
            continue

        # No en posición: evaluar entrada (respetando cooldown)
        if breakout_vals[i] and (i - last_entry_idx) > cooldown_bars:
            entries.iloc[i] = True
            in_position = True
            entry_idx = i
            entry_low = low_vals[i]
            last_entry_idx = i

    return entries, exits