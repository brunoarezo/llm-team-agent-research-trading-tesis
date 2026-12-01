import numpy as np
import pandas as pd

PARAM_SPACE = {
    "norm_n": (10, 120, "int"),
    "z_n": (10, 120, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "hold_max": (6, 96, "int"),
}


def indicators(df_a, df_b, norm_n, z_n, z_entry, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    inv_b = 1.0 / close_b

    # Retornos acumulados (normalizados por ventana) de cada pata,
    # usando solo información pasada (shift positivo = hacia atras).
    cum_ret_a = close_a / close_a.shift(norm_n) - 1.0
    cum_ret_b_inv = inv_b / inv_b.shift(norm_n) - 1.0

    spread = cum_ret_a - cum_ret_b_inv

    spread_mean = spread.rolling(window=z_n, min_periods=z_n).mean()
    spread_std = spread.rolling(window=z_n, min_periods=z_n).std()

    zscore = (spread - spread_mean) / spread_std
    zscore = zscore.replace([np.inf, -np.inf], np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["inv_b"] = inv_b
    out["cum_ret_a"] = cum_ret_a
    out["cum_ret_b_inv"] = cum_ret_b_inv
    out["spread"] = spread
    out["spread_mean"] = spread_mean
    out["spread_std"] = spread_std
    out["zscore"] = zscore
    return out


def generate_signals(df_a, df_b, norm_n, z_n, z_entry, hold_max):
    ind = indicators(df_a, df_b, norm_n, z_n, z_entry, hold_max)
    z = ind["zscore"]
    idx = z.index
    n = len(idx)

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    z_vals = z.to_numpy()

    position = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]
        if np.isnan(zi):
            continue

        if position == 0:
            if zi < -z_entry:
                entries_long.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif zi > z_entry:
                entries_short.iloc[i] = True
                position = -1
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            if position == 1:
                if zi >= 0.0 or bars_in_pos >= hold_max:
                    exits_long.iloc[i] = True
                    position = 0
                    bars_in_pos = 0
            elif position == -1:
                if zi <= 0.0 or bars_in_pos >= hold_max:
                    exits_short.iloc[i] = True
                    position = 0
                    bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short