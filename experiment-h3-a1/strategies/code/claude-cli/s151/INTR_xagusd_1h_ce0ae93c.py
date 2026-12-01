import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (6, 14, "int"),
    "filtro_n": (3, 30, "int"),
    "hold_bars": (1, 8, "int"),
    "min_dist_min": (0.0, 1.5, "float"),
}


def indicators(df, hora_entrada, filtro_n, hold_bars, min_dist_min):
    idx = df.index
    hour = idx.hour
    dow = idx.dayofweek  # 0=lunes ... 6=domingo

    rolling_min = df["low"].shift(1).rolling(window=filtro_n, min_periods=filtro_n).min()

    dist_to_min = (df["close"] - rolling_min) / rolling_min * 100.0

    out = pd.DataFrame(index=idx)
    out["hour"] = hour
    out["dow"] = dow
    out["rolling_min"] = rolling_min
    out["dist_to_min_pct"] = dist_to_min
    return out


def generate_signals(df, hora_entrada, filtro_n, hold_bars, min_dist_min):
    idx = df.index
    hour = idx.hour
    dow = idx.dayofweek

    rolling_min = df["low"].shift(1).rolling(window=filtro_n, min_periods=filtro_n).min()
    dist_to_min_pct = (df["close"] - rolling_min) / rolling_min * 100.0

    is_target_day = (dow == 1) | (dow == 2) | (dow == 3)  # martes, miercoles, jueves
    is_entry_hour = hour == hora_entrada
    not_capitulating = dist_to_min_pct >= min_dist_min

    entries = is_target_day & is_entry_hour & not_capitulating & rolling_min.notna()
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=idx)

    entry_positions = np.flatnonzero(entries.to_numpy())
    day_codes = idx.year * 400 + idx.dayofyear

    for pos in entry_positions:
        target_pos = pos + hold_bars
        if target_pos >= n:
            continue
        entry_day = day_codes[pos]
        exit_day = day_codes[target_pos]
        if exit_day != entry_day:
            continue
        exits.iloc[target_pos] = True

    return entries, exits