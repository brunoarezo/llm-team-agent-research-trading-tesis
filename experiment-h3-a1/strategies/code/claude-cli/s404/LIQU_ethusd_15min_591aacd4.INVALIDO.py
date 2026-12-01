import pandas as pd
import numpy as np

PARAM_SPACE = {
    "mecha_frac": (0.3, 0.9, "float"),
    "lookback": (5, 50, "int"),
    "vol_mult": (1.0, 4.0, "float"),
    "hold_bars": (1, 20, "int"),
}


def indicators(df, mecha_frac, lookback, vol_mult, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    rng = (high - low).replace(0.0, np.nan)
    recovery_frac = (close - low) / rng

    # Comparaciones estrictamente contra barras PREVIAS (excluye la barra actual)
    prior_low_min = low.shift(1).rolling(window=lookback, min_periods=lookback).min()
    prior_vol_mean = volume.shift(1).rolling(window=lookback, min_periods=lookback).mean()

    vol_ratio = volume / prior_vol_mean.replace(0.0, np.nan)
    low_break = prior_low_min - low  # positivo si el low actual perforó el mínimo previo

    out = pd.DataFrame(index=df.index)
    out["recovery_frac"] = recovery_frac
    out["prior_low_min"] = prior_low_min
    out["low_break"] = low_break
    out["prior_vol_mean"] = prior_vol_mean
    out["vol_ratio"] = vol_ratio
    return out


def generate_signals(df, mecha_frac, lookback, vol_mult, hold_bars):
    ind = indicators(df, mecha_frac, lookback, vol_mult, hold_bars)

    recovery_frac = ind["recovery_frac"]
    low_break = ind["low_break"]
    vol_ratio = ind["vol_ratio"]

    raw_signal = (
        (recovery_frac > mecha_frac)
        & (low_break > 0.0)
        & (vol_ratio > vol_mult)
    ).fillna(False)

    high = df["high"].values
    low = df["low"].values
    n = len(df)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_trade = 0
    entry_high = np.nan
    entry_low = np.nan

    raw_signal_vals = raw_signal.values

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            hit_target = high[i] >= entry_high
            hit_stop = low[i] <= entry_low
            timed_out = bars_in_trade >= hold_bars
            if hit_target or hit_stop or timed_out:
                exits[i] = True
                in_position = False
                bars_in_trade = 0
                entry_high = np.nan
                entry_low = np.nan
            continue

        if raw_signal_vals[i]:
            entries[i] = True
            in_position = True
            bars_in_trade = 0
            entry_high = high[i]
            entry_low = low[i]

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits