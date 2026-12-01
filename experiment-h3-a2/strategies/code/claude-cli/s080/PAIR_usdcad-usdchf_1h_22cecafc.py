import numpy as np
import pandas as pd

PARAM_SPACE = {
    "lookback": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.0, 1.5, "float"),
    "hold_max": (24, 240, "int"),
    "vol_lookback": (100, 1000, "int"),
}


def indicators(df_a, df_b, lookback, z_entry, z_exit, hold_max, vol_lookback):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b

    # Media y desviación móviles calculadas sobre las 'lookback' barras
    # previas a la actual (shift(1) tras el rolling excluye la barra en curso).
    mean = spread.rolling(lookback).mean().shift(1)
    std = spread.rolling(lookback).std().shift(1)

    zscore = (spread - mean) / std

    # Percentil 20 de la desviación móvil sobre 'vol_lookback' barras,
    # calculado de forma causal (ventana terminando en la barra actual,
    # y 'std' ya es en sí misma una serie causal).
    std_pct20 = std.rolling(vol_lookback).quantile(0.2)
    vol_ok = std >= std_pct20

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["mean"] = mean
    out["std"] = std
    out["zscore"] = zscore
    out["std_pct20"] = std_pct20
    out["vol_ok"] = vol_ok.astype(float)
    return out


def generate_signals(df_a, df_b, lookback, z_entry, z_exit, hold_max, vol_lookback):
    ind = indicators(df_a, df_b, lookback, z_entry, z_exit, hold_max, vol_lookback)
    z = ind["zscore"].to_numpy()
    vol_ok = ind["vol_ok"].to_numpy() > 0.5

    n = len(df_a)
    valid = ~np.isnan(z)

    long_entry_raw = valid & vol_ok & (z <= -z_entry)
    short_entry_raw = valid & vol_ok & (z >= z_entry)
    exit_long_raw = valid & (z >= -z_exit)
    exit_short_raw = valid & (z <= z_exit)

    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    position = 0  # 0 = flat, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        if not valid[i]:
            continue

        if position == 0:
            if long_entry_raw[i]:
                position = 1
                bars_in_pos = 0
                entries_long[i] = True
            elif short_entry_raw[i]:
                position = -1
                bars_in_pos = 0
                entries_short[i] = True

        elif position == 1:
            bars_in_pos += 1
            if exit_long_raw[i] or bars_in_pos >= hold_max:
                exits_long[i] = True
                position = 0
                bars_in_pos = 0

        elif position == -1:
            bars_in_pos += 1
            if exit_short_raw[i] or bars_in_pos >= hold_max:
                exits_short[i] = True
                position = 0
                bars_in_pos = 0

    idx = df_a.index
    return (
        pd.Series(entries_long, index=idx),
        pd.Series(exits_long, index=idx),
        pd.Series(entries_short, index=idx),
        pd.Series(exits_short, index=idx),
    )