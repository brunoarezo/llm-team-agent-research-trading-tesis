import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (5, 30, "int"),
    "exit_lookback": (5, 30, "int"),
    "hold_max": (5, 60, "int"),
    "stop_atr": (0.5, 4.0, "float"),
}


def indicators(df, lookback, exit_lookback, hold_max, stop_atr):
    lookback = int(lookback)
    exit_lookback = int(exit_lookback)

    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_low_min = low.shift(1).rolling(lookback, min_periods=lookback).min()
    prev_high_max = high.shift(1).rolling(exit_lookback, min_periods=exit_lookback).max()

    midpoint = low + 0.5 * (high - low)

    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr14 = true_range.rolling(14, min_periods=14).mean()

    stop_level = low - stop_atr * atr14

    sweep_raw = (
        (low < prev_low_min) & (close > prev_low_min) & (close > midpoint)
    ).astype(float)

    out = pd.DataFrame(
        {
            "prev_low_min": prev_low_min,
            "prev_high_max": prev_high_max,
            "midpoint": midpoint,
            "atr14": atr14,
            "stop_level": stop_level,
            "sweep_raw": sweep_raw,
        },
        index=df.index,
    )
    return out


def generate_signals(df, lookback, exit_lookback, hold_max, stop_atr):
    lookback = int(lookback)
    exit_lookback = int(exit_lookback)
    hold_max = int(hold_max)

    ind = indicators(df, lookback, exit_lookback, hold_max, stop_atr)

    close = df["close"]
    low = df["low"]

    sweep = (
        (low < ind["prev_low_min"])
        & (close > ind["prev_low_min"])
        & (close > ind["midpoint"])
    )
    entries = sweep.reindex(df.index).fillna(False).astype(bool)

    n = len(df)
    idx_arr = np.arange(n)
    entry_positions_raw = np.where(entries.to_numpy(), idx_arr.astype(float), np.nan)
    entry_positions = pd.Series(entry_positions_raw, index=df.index).ffill()
    has_open_entry = entry_positions.notna()
    bars_since_entry = pd.Series(idx_arr.astype(float), index=df.index) - entry_positions

    target_exit = (close > ind["prev_high_max"]) & has_open_entry
    time_exit = has_open_entry & (bars_since_entry >= hold_max)

    stop_level_at_entry = ind["stop_level"].where(entries).ffill()
    stop_exit = has_open_entry & (close < stop_level_at_entry)

    exits_raw = target_exit | time_exit | stop_exit
    exits = exits_raw.reindex(df.index).fillna(False).astype(bool)

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits