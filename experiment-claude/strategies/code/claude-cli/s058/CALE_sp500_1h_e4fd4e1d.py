import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hold_bars": (3, 7, "int"),
    "filtro_extension": (20, 40, "int"),
}

def indicators(df, hold_bars, filtro_extension):
    dow = pd.Series(df.index.dayofweek, index=df.index)
    hour = pd.Series(df.index.hour, index=df.index)

    is_new_day = (dow != dow.shift(1))
    session_open = is_new_day.fillna(False)

    is_mon_tue = dow.isin([0, 1])

    rolling_max_close = df["close"].shift(1).rolling(
        window=filtro_extension, min_periods=filtro_extension
    ).max()
    prev_close = df["close"].shift(1)
    not_extended = prev_close < rolling_max_close

    out = pd.DataFrame(index=df.index)
    out["dow"] = dow
    out["hour"] = hour
    out["session_open"] = session_open.astype(int)
    out["is_mon_tue"] = is_mon_tue.astype(int)
    out["prev_close"] = prev_close
    out["rolling_max_close"] = rolling_max_close
    out["not_extended"] = not_extended.astype(float)
    return out

def generate_signals(df, hold_bars, filtro_extension):
    ind = indicators(df, hold_bars, filtro_extension)

    session_open = ind["session_open"].astype(bool)
    is_mon_tue = ind["is_mon_tue"].astype(bool)
    not_extended = ind["not_extended"].fillna(0).astype(bool)

    entries = session_open & is_mon_tue & not_extended
    entries = entries.fillna(False)

    entry_idx = np.flatnonzero(entries.to_numpy())
    exits = pd.Series(False, index=df.index)
    n = len(df)
    exit_positions = entry_idx + hold_bars
    valid = exit_positions < n
    exits.iloc[exit_positions[valid]] = True

    entries = entries.reindex(df.index, fill_value=False)
    exits = exits.reindex(df.index, fill_value=False)

    return entries, exits