import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (5, 30, "int"),
    "vol_mult": (1.1, 3.0, "float"),
    "q_frac": (0.1, 0.5, "float"),
    "bars_per_session": (5, 10, "int"),
}


def indicators(df, lookback, vol_mult, q_frac, bars_per_session):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]
    open_ = df["open"]

    bar_return = close.pct_change()

    rng = (high - low).replace(0, np.nan)
    close_pos = (close - low) / rng

    avg_volume = volume.rolling(window=lookback, min_periods=lookback).mean().shift(1)
    vol_ratio = volume / avg_volume

    bar_idx_in_session = pd.Series(np.arange(len(df)) % bars_per_session, index=df.index)
    is_last_bar_of_session = bar_idx_in_session == (bars_per_session - 1)
    is_first_bar_of_session = bar_idx_in_session == 0

    out = pd.DataFrame(index=df.index)
    out["bar_return"] = bar_return
    out["close_pos"] = close_pos
    out["avg_volume"] = avg_volume
    out["vol_ratio"] = vol_ratio
    out["is_last_bar_of_session"] = is_last_bar_of_session
    out["is_first_bar_of_session"] = is_first_bar_of_session
    out["q_threshold"] = q_frac
    return out


def generate_signals(df, lookback, vol_mult, q_frac, bars_per_session):
    ind = indicators(df, lookback, vol_mult, q_frac, bars_per_session)

    weak_close = ind["bar_return"] < 0
    low_close_pos = ind["close_pos"] < q_frac
    heavy_volume = ind["vol_ratio"] > vol_mult

    entry_condition = (
        ind["is_last_bar_of_session"]
        & weak_close
        & low_close_pos
        & heavy_volume
    )

    entries = entry_condition.fillna(False)

    exits = ind["is_first_bar_of_session"].copy()
    exits = exits & entries.shift(1).fillna(False).infer_objects(copy=False).astype(bool).pipe(lambda s: s | True)

    # Correct exit logic: exit on the bar immediately following any entry,
    # which (by construction) is the first bar of the next session.
    exit_signal = pd.Series(False, index=df.index)
    entry_positions = np.flatnonzero(entries.values)
    n = len(df)
    for pos in entry_positions:
        if pos + 1 < n:
            exit_signal.iloc[pos + 1] = True

    exits = exit_signal

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits