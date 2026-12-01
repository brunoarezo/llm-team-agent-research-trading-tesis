import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_inicio": (4, 12, "int"),
    "m": (15, 60, "int"),
    "h": (2, 8, "int"),
    "s": (1.0, 3.0, "float"),
}


def indicators(df, hora_inicio, m, h, s):
    close = df["close"]
    sma_m = close.rolling(window=m, min_periods=m).mean()
    ret = close.pct_change()
    std_m = ret.rolling(window=m, min_periods=m).std()

    hour = df.index.hour
    dow = df.index.dayofweek  # lunes=0 ... domingo=6

    is_mid_week = pd.Series(np.isin(dow, [1, 2, 3]), index=df.index)
    is_start_hour = pd.Series(hour >= hora_inicio, index=df.index)
    prev_close_above_sma = close.shift(1) > sma_m.shift(1)

    out = pd.DataFrame(index=df.index)
    out["sma_m"] = sma_m
    out["std_m"] = std_m
    out["is_mid_week"] = is_mid_week
    out["is_start_hour"] = is_start_hour
    out["prev_close_above_sma"] = prev_close_above_sma
    return out


def generate_signals(df, hora_inicio, m, h, s):
    ind = indicators(df, hora_inicio, m, h, s)
    close = df["close"]

    entries = ind["is_mid_week"] & ind["is_start_hour"] & ind["prev_close_above_sma"]
    entries = entries.fillna(False)

    # Evitar entradas repetidas: solo la primera barra del bloque horario/día válido
    entries = entries & (~entries.shift(1).fillna(False) | ~ind["is_mid_week"].shift(1).fillna(False))

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.where(entries.values)[0]
    close_vals = close.values
    std_vals = ind["std_m"].values

    for i in entry_idx:
        entry_price = close_vals[i]
        std_at_entry = std_vals[i]
        time_exit = min(i + h, n - 1)
        stop_hit_idx = None

        if not np.isnan(std_at_entry):
            for j in range(i + 1, time_exit + 1):
                cum_ret = (close_vals[j] / entry_price) - 1.0
                if cum_ret < -s * std_at_entry:
                    stop_hit_idx = j
                    break

        exit_idx = stop_hit_idx if stop_hit_idx is not None else time_exit
        if exit_idx < n:
            exits.iloc[exit_idx] = True

    return entries, exits