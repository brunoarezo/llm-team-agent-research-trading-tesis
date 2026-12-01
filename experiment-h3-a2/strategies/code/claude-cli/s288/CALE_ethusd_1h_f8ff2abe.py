import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (0, 12, "int"),
    "n_ma": (5, 60, "int"),
    "hora_salida": (0, 12, "int"),
    "max_barras": (24, 60, "int"),
}


def indicators(df, hora_entrada, n_ma, hora_salida, max_barras):
    close = df["close"]
    ma = close.rolling(window=n_ma, min_periods=n_ma).mean()

    idx = df.index
    dow = pd.Series(idx.dayofweek, index=idx)
    hour = pd.Series(idx.hour, index=idx)

    out = pd.DataFrame(index=idx)
    out["ma"] = ma
    out["close_below_ma"] = (close < ma).astype(float)
    out["dow"] = dow.astype(float)
    out["hour"] = hour.astype(float)
    out["is_saturday_entry_hour"] = ((dow == 5) & (hour == hora_entrada)).astype(float)
    out["is_monday_exit_hour"] = ((dow == 0) & (hour == hora_salida)).astype(float)

    return out


def generate_signals(df, hora_entrada, n_ma, hora_salida, max_barras):
    close = df["close"]
    ma = close.rolling(window=n_ma, min_periods=n_ma).mean()

    idx = df.index
    dow = pd.Series(idx.dayofweek, index=idx)
    hour = pd.Series(idx.hour, index=idx)

    is_saturday_entry_hour = (dow == 5) & (hour == hora_entrada)
    is_monday_exit_hour = (dow == 0) & (hour == hora_salida)

    ma_shifted = ma.shift(1)
    close_below_ma = close < ma_shifted

    entries = (is_saturday_entry_hour & close_below_ma).fillna(False)
    entries = entries.astype(bool)

    exits = pd.Series(False, index=idx)

    entry_positions = np.flatnonzero(entries.to_numpy())
    n = len(idx)
    monday_exit_arr = is_monday_exit_hour.fillna(False).to_numpy()

    for pos in entry_positions:
        limit = min(pos + max_barras, n - 1)
        window_slice = monday_exit_arr[pos + 1: limit + 1]
        hit = np.flatnonzero(window_slice)
        if hit.size > 0:
            exit_pos = pos + 1 + hit[0]
        else:
            exit_pos = limit
        exits.iloc[exit_pos] = True

    entries = entries & ~exits

    return entries, exits