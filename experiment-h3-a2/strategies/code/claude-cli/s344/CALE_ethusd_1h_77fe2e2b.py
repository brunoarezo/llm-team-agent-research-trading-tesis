import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (0, 23, "int"),
    "ma_len": (10, 100, "int"),
    "hold_bars": (10, 60, "int"),
    "stop_len": (10, 60, "int"),
}


def indicators(df, hora_entrada, ma_len, hold_bars, stop_len):
    close = df["close"]

    ma = close.rolling(ma_len, min_periods=ma_len).mean()
    rolling_min = close.rolling(stop_len, min_periods=stop_len).min()

    is_monday = pd.Series(df.index.dayofweek == 0, index=df.index)
    is_hour = pd.Series(df.index.hour == hora_entrada, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["rolling_min_stop"] = rolling_min
    out["is_monday"] = is_monday.astype(float)
    out["is_entry_hour"] = is_hour.astype(float)
    out["close_above_ma"] = (close > ma).astype(float)

    return out


def generate_signals(df, hora_entrada, ma_len, hold_bars, stop_len):
    close = df["close"]

    ma = close.rolling(ma_len, min_periods=ma_len).mean()
    rolling_min = close.rolling(stop_len, min_periods=stop_len).min()

    is_monday = df.index.dayofweek == 0
    is_hour = df.index.hour == hora_entrada

    # Condición materializada con la barra cerrada anterior (evita look-ahead)
    close_prev = close.shift(1)
    ma_prev = ma.shift(1)
    above_ma_prev = close_prev > ma_prev

    entry_condition = pd.Series(is_monday & is_hour, index=df.index) & above_ma_prev
    entries = entry_condition.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_indices = np.flatnonzero(entries.to_numpy())
    close_vals = close.to_numpy()
    stop_vals = rolling_min.to_numpy()

    for idx in entry_indices:
        stop_level = stop_vals[idx - 1] if idx - 1 >= 0 else np.nan
        exit_idx = None
        time_exit_idx = min(idx + hold_bars, n - 1)

        for j in range(idx + 1, time_exit_idx + 1):
            if not np.isnan(stop_level) and close_vals[j] < stop_level:
                exit_idx = j
                break
        if exit_idx is None:
            exit_idx = time_exit_idx

        exits.iloc[exit_idx] = True

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits