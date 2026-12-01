import pandas as pd
import numpy as np

PARAM_SPACE = {
    "zwin": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.0, 1.0, "float"),
    "max_hold": (6, 60, "int"),
}


def _compute_zscore(df_a, df_b, zwin):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b
    mean = spread.rolling(window=zwin, min_periods=zwin).mean()
    std = spread.rolling(window=zwin, min_periods=zwin).std()
    z = (spread - mean) / std
    return spread, mean, std, z


def indicators(df_a, df_b, zwin, z_entry, z_exit, max_hold):
    spread, mean, std, z = _compute_zscore(df_a, df_b, zwin)
    out = pd.DataFrame(index=df_a.index)
    out["log_a"] = np.log(df_a["close"])
    out["log_b"] = np.log(df_b["close"])
    out["spread"] = spread
    out["spread_mean"] = mean
    out["spread_std"] = std
    out["zscore"] = z
    return out


def generate_signals(df_a, df_b, zwin, z_entry, z_exit, max_hold):
    _, _, _, z = _compute_zscore(df_a, df_b, zwin)

    n = len(z)
    idx = z.index
    z_vals = z.to_numpy()

    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    position = 0  # 0 = sin posicion, 1 = largo spread, -1 = corto spread
    bars_held = 0

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            continue

        if position == 0:
            if zi < -z_entry:
                entries_long[i] = True
                position = 1
                bars_held = 0
            elif zi > z_entry:
                entries_short[i] = True
                position = -1
                bars_held = 0
        else:
            bars_held += 1
            if position == 1:
                if abs(zi) <= z_exit or bars_held >= max_hold:
                    exits_long[i] = True
                    position = 0
                    bars_held = 0
            elif position == -1:
                if abs(zi) <= z_exit or bars_held >= max_hold:
                    exits_short[i] = True
                    position = 0
                    bars_held = 0

    entradas_largo = pd.Series(entries_long, index=idx)
    salidas_largo = pd.Series(exits_long, index=idx)
    entradas_corto = pd.Series(entries_short, index=idx)
    salidas_corto = pd.Series(exits_short, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto