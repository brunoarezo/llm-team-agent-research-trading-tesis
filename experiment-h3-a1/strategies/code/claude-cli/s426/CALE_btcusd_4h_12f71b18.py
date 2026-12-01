import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_dow": (0, 2, "int"),
    "hold_bars": (3, 18, "int"),
    "lookback_bars": (6, 18, "int"),
    "prev_ret_max": (0.01, 0.99, "float"),
}


def indicators(df, entry_dow, hold_bars, lookback_bars, prev_ret_max):
    close = df["close"]

    dow = pd.Series(df.index.dayofweek, index=df.index)

    # Barra de inicio de cada día de la semana (primera barra con ese dow
    # distinto del dow de la barra previa)
    is_day_start = (dow != dow.shift(1)).fillna(True)

    prev_ret = close.pct_change(lookback_bars)

    out = pd.DataFrame(index=df.index)
    out["dow"] = dow
    out["is_day_start"] = is_day_start.astype(float)
    out["prev_ret"] = prev_ret
    return out


def generate_signals(df, entry_dow, hold_bars, lookback_bars, prev_ret_max):
    ind = indicators(df, entry_dow, hold_bars, lookback_bars, prev_ret_max)

    dow = ind["dow"]
    is_day_start = ind["is_day_start"] > 0.5
    prev_ret = ind["prev_ret"]

    entries = is_day_start & (dow == entry_dow) & (prev_ret < prev_ret_max)
    entries = entries.fillna(False)

    n = len(df)
    entry_idx = np.flatnonzero(entries.to_numpy())

    exits = pd.Series(False, index=df.index)
    exit_positions = entry_idx + hold_bars
    exit_positions = exit_positions[exit_positions < n]
    if len(exit_positions) > 0:
        exits.iloc[exit_positions] = True

    return entries, exits