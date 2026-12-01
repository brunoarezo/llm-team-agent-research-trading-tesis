import pandas as pd
import numpy as np

PARAM_SPACE = {
    "tick_n": (10, 80, "int"),
    "tick_mult": (0.2, 0.9, "float"),
    "hold_bars": (1, 12, "int"),
    "min_tick_n_floor": (5, 40, "int"),
}


def indicators(df, tick_n, tick_mult, hold_bars, min_tick_n_floor):
    volume = df["volume"]
    min_periods = min(tick_n, min_tick_n_floor)

    avg_tick_volume = volume.rolling(window=tick_n, min_periods=min_periods).mean()
    rel_tick_volume = volume / avg_tick_volume

    bar_down = df["close"] < df["open"]

    out = pd.DataFrame(index=df.index)
    out["avg_tick_volume"] = avg_tick_volume
    out["rel_tick_volume"] = rel_tick_volume
    out["bar_down"] = bar_down
    out["low_activity"] = rel_tick_volume < tick_mult
    return out


def generate_signals(df, tick_n, tick_mult, hold_bars, min_tick_n_floor):
    ind = indicators(df, tick_n, tick_mult, hold_bars, min_tick_n_floor)

    entries = (ind["low_activity"] & ind["bar_down"]).fillna(False)

    entry_idx = np.flatnonzero(entries.to_numpy())
    exits = pd.Series(False, index=df.index)
    n = len(df)
    exit_positions = entry_idx + hold_bars
    exit_positions = exit_positions[exit_positions < n]
    exits.iloc[exit_positions] = True

    return entries, exits