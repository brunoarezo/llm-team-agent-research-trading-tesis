import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (14, 23, "int"),
    "hora_salida": (0, 10, "int"),
    "close_pos": (0.5, 0.9, "float"),
    "vol_min_mult": (0.7, 1.8, "float"),
    "hold_max": (3, 12, "int"),
}


def _snap_hour(target_hour, valid_hours):
    # Ajusta la hora deseada a la hora real más cercana presente en la rejilla
    # de barras de 2h del dataframe (evita que el parámetro pida una hora que
    # nunca coincide con el cierre de ninguna barra, lo que anularía la señal).
    target_hour = int(round(target_hour)) % 24
    dist_fwd = (valid_hours - target_hour) % 24
    dist_bwd = (target_hour - valid_hours) % 24
    diffs = np.minimum(dist_fwd, dist_bwd)
    return int(valid_hours[np.argmin(diffs)])


def indicators(df, hora_entrada, hora_salida, close_pos, vol_min_mult, hold_max):
    valid_hours = np.unique(df.index.hour)
    eff_entrada = _snap_hour(hora_entrada, valid_hours)
    eff_salida = _snap_hour(hora_salida, valid_hours)

    rng = (df["high"] - df["low"]).replace(0, np.nan)
    close_range_pos = (df["close"] - df["low"]) / rng

    vol_avg_prev = df["volume"].rolling(20, min_periods=5).mean().shift(1)
    vol_ratio = df["volume"] / vol_avg_prev

    out = pd.DataFrame(index=df.index)
    out["close_range_pos"] = close_range_pos
    out["vol_ratio"] = vol_ratio
    out["hour"] = df.index.hour.values
    out["is_entry_hour"] = (df.index.hour == eff_entrada).astype(int)
    out["is_exit_hour"] = (df.index.hour == eff_salida).astype(int)
    return out


def generate_signals(df, hora_entrada, hora_salida, close_pos, vol_min_mult, hold_max):
    ind = indicators(df, hora_entrada, hora_salida, close_pos, vol_min_mult, hold_max)

    entry_hour_match = ind["is_entry_hour"].astype(bool)
    exit_hour_match = ind["is_exit_hour"].astype(bool)
    firm_close = ind["close_range_pos"] > close_pos
    vol_ok = ind["vol_ratio"] >= vol_min_mult

    entry_condition = (entry_hour_match & firm_close & vol_ok).fillna(False).to_numpy()
    exit_hour_arr = exit_hour_match.fillna(False).to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_since_entry = 0

    for i in range(n):
        if in_position:
            bars_since_entry += 1
            if exit_hour_arr[i] or bars_since_entry >= hold_max:
                exits[i] = True
                in_position = False

        if (not in_position) and entry_condition[i]:
            entries[i] = True
            in_position = True
            bars_since_entry = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits