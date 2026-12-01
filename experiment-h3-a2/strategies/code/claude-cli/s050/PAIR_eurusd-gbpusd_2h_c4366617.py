import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.5, "float"),
    "hold_max": (10, 200, "int"),
    "vol_window": (100, 1000, "int"),
}


def indicators(df_a, df_b, ventana, entry_z, exit_z, hold_max, vol_window):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"].astype(float)
    close_b = df_b.loc[idx, "close"].astype(float)

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    # log-precio normalizado a la primera barra (constante causal, no usa datos futuros)
    norm_a = log_a - log_a.iloc[0]
    norm_b = log_b - log_b.iloc[0]

    spread = norm_a - norm_b
    spread_mean = spread.rolling(ventana).mean()
    spread_std = spread.rolling(ventana).std()
    z = (spread - spread_mean) / spread_std

    # mediana causal de la volatilidad del spread en una ventana de vol_window barras
    std_median = spread_std.rolling(vol_window).median()
    vol_ok = spread_std > std_median

    out = pd.DataFrame(index=idx)
    out["log_a"] = log_a
    out["log_b"] = log_b
    out["spread"] = spread
    out["spread_mean"] = spread_mean
    out["spread_std"] = spread_std
    out["zscore"] = z
    out["std_median"] = std_median
    out["vol_ok"] = vol_ok.astype(float)

    return out


def generate_signals(df_a, df_b, ventana, entry_z, exit_z, hold_max, vol_window):
    ind = indicators(df_a, df_b, ventana, entry_z, exit_z, hold_max, vol_window)
    idx = ind.index

    z = ind["zscore"]
    vol_ok = ind["vol_ok"].fillna(0).astype(bool)

    n = len(idx)
    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    z_vals = z.values
    vol_vals = vol_ok.values

    position = 0  # 0 = flat, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]
        if math.isnan(zi):
            continue

        if position == 0:
            if vol_vals[i] and zi < -entry_z:
                entries_long[i] = True
                position = 1
                bars_in_pos = 0
            elif vol_vals[i] and zi > entry_z:
                entries_short[i] = True
                position = -1
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            if position == 1:
                if abs(zi) < exit_z or bars_in_pos >= hold_max:
                    exits_long[i] = True
                    position = 0
                    bars_in_pos = 0
            elif position == -1:
                if abs(zi) < exit_z or bars_in_pos >= hold_max:
                    exits_short[i] = True
                    position = 0
                    bars_in_pos = 0

    entries_long_s = pd.Series(entries_long, index=idx)
    exits_long_s = pd.Series(exits_long, index=idx)
    entries_short_s = pd.Series(entries_short, index=idx)
    exits_short_s = pd.Series(exits_short, index=idx)

    return entries_long_s, exits_long_s, entries_short_s, exits_short_s