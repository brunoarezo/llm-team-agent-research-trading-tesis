import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_n": (10, 120, "int"),
    "z_n_largo": (100, 500, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "flat_k": (0.1, 2.0, "float"),
    "hold_max": (10, 200, "int"),
}

# Umbral de salida del z-score: constante fija (no es un parámetro libre,
# no escala la posición ni cambia la naturaleza de la señal de entrada).
_Z_EXIT = 0.25


def indicators(df_a, df_b, z_n, z_n_largo, z_entry, flat_k, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ratio = np.log(close_a / close_b)

    mean_short = log_ratio.rolling(window=z_n, min_periods=z_n).mean()
    std_short = log_ratio.rolling(window=z_n, min_periods=z_n).std()

    mean_long = log_ratio.rolling(window=z_n_largo, min_periods=z_n_largo).mean()
    std_long = log_ratio.rolling(window=z_n_largo, min_periods=z_n_largo).std()

    zscore = (log_ratio - mean_short) / std_short

    mean_diff = (mean_short - mean_long).abs()
    flat_threshold = flat_k * std_long
    flat_ok = (mean_diff < flat_threshold).astype(float)

    out = pd.DataFrame(
        {
            "log_ratio": log_ratio,
            "mean_short": mean_short,
            "std_short": std_short,
            "mean_long": mean_long,
            "std_long": std_long,
            "zscore": zscore,
            "mean_diff": mean_diff,
            "flat_threshold": flat_threshold,
            "flat_ok": flat_ok,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, z_n, z_n_largo, z_entry, flat_k, hold_max):
    ind = indicators(df_a, df_b, z_n, z_n_largo, z_entry, flat_k, hold_max)

    idx = ind.index
    z_vals = ind["zscore"].values
    flat_vals = ind["flat_ok"].values

    n = len(idx)
    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    state = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    bars_in_trade = 0

    for i in range(n):
        zi = z_vals[i]
        fi = flat_vals[i]

        zi_valid = not np.isnan(zi)
        flat_valid = not np.isnan(fi) and bool(fi)
        can_entry = zi_valid and flat_valid

        if state == 0:
            if can_entry and zi < -z_entry:
                entries_long[i] = True
                state = 1
                bars_in_trade = 0
            elif can_entry and zi > z_entry:
                entries_short[i] = True
                state = -1
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            time_stop = bars_in_trade >= hold_max
            z_back_to_mean = zi_valid and abs(zi) < _Z_EXIT

            if state == 1 and (z_back_to_mean or time_stop):
                exits_long[i] = True
                state = 0
                bars_in_trade = 0
            elif state == -1 and (z_back_to_mean or time_stop):
                exits_short[i] = True
                state = 0
                bars_in_trade = 0

    entries_long = pd.Series(entries_long, index=idx)
    exits_long = pd.Series(exits_long, index=idx)
    entries_short = pd.Series(entries_short, index=idx)
    exits_short = pd.Series(exits_short, index=idx)

    return entries_long, exits_long, entries_short, exits_short