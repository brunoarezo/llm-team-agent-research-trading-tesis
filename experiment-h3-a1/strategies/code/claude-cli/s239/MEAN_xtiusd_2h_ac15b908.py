import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_rango": (5, 30, "int"),
    "exp_mult": (1.1, 3.0, "float"),
    "pos_band": (0.05, 0.20, "float"),
    "hold_bars": (2, 20, "int"),
}


def indicators(df, n_rango, exp_mult, pos_band, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    rng = high - low
    avg_rng = rng.shift(1).rolling(window=n_rango, min_periods=n_rango).mean()

    denom = rng.replace(0.0, np.nan)
    close_pos = (close - low) / denom

    close_prior = close.shift(n_rango)
    close_diff = close - close_prior

    expansion_ratio = rng / avg_rng

    out = pd.DataFrame(
        {
            "range": rng,
            "avg_range": avg_rng,
            "expansion_ratio": expansion_ratio,
            "close_pos": close_pos,
            "close_prior": close_prior,
            "close_diff": close_diff,
            "signal_high": high,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_rango, exp_mult, pos_band, hold_bars):
    ind = indicators(df, n_rango, exp_mult, pos_band, hold_bars)

    lo_band = 0.5 - pos_band
    hi_band = 0.5 + pos_band

    entry_cond = (
        (ind["expansion_ratio"] > exp_mult)
        & (ind["close_pos"] >= lo_band)
        & (ind["close_pos"] <= hi_band)
        & (ind["close_diff"] < 0)
    ).fillna(False)

    high = df["high"].to_numpy()
    entry_arr = entry_cond.to_numpy()
    n = len(df)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    signal_high = np.nan

    for i in range(n):
        if not in_position:
            if entry_arr[i]:
                entries[i] = True
                in_position = True
                entry_idx = i
                signal_high = high[i]
        else:
            bars_held = i - entry_idx
            if high[i] > signal_high:
                exits[i] = True
                in_position = False
            elif bars_held >= hold_bars:
                exits[i] = True
                in_position = False

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits