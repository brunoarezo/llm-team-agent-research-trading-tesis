import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback": (10, 120, "int"),
    "z_entry": (1.2, 4.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "z_stop": (3.0, 7.0, "float"),
    "max_hold": (5, 50, "int"),
}


def indicators(df_a, df_b, lookback, z_entry, z_exit, z_stop, max_hold):
    # Alinear solo barras comunes (sesión regular compartida entre ambos activos)
    common_idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[common_idx, "close"].astype(float)
    close_b = df_b.loc[common_idx, "close"].astype(float)

    d = np.log(close_a) - np.log(close_b)
    mean = d.rolling(lookback, min_periods=lookback).mean()
    std = d.rolling(lookback, min_periods=lookback).std()
    z = (d - mean) / std

    # Régimen de dispersión: percentil 90 de la propia std en las últimas 500 barras (causal)
    std_pct90 = std.rolling(500, min_periods=lookback).quantile(0.9)

    out = pd.DataFrame(
        {
            "d": d,
            "mean": mean,
            "std": std,
            "z": z,
            "std_pct90": std_pct90,
        },
        index=common_idx,
    )
    return out


def generate_signals(df_a, df_b, lookback, z_entry, z_exit, z_stop, max_hold):
    ind = indicators(df_a, df_b, lookback, z_entry, z_exit, z_stop, max_hold)
    idx = ind.index
    n = len(idx)

    z = ind["z"]
    std = ind["std"]
    pct90 = ind["std_pct90"]

    valid = z.notna() & std.notna() & pct90.notna()
    regime_ok = (std <= pct90) & valid

    entry_long_cond = ((z < -z_entry) & regime_ok).to_numpy()
    entry_short_cond = ((z > z_entry) & regime_ok).to_numpy()
    exit_cond = ((z.abs() < z_exit) & valid).to_numpy()
    stop_cond = ((z.abs() > z_stop) & valid).to_numpy()

    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        if position == 1:
            bars_in_pos += 1
            must_exit = exit_cond[i] or stop_cond[i] or bars_in_pos >= max_hold or entry_short_cond[i]
            if must_exit:
                exits_long[i] = True
                position = 0
                bars_in_pos = 0
                # Giro directo: si la contraria dispara en la misma barra, se abre ya cerrada la anterior
                if entry_short_cond[i]:
                    entries_short[i] = True
                    position = -1
                    bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            must_exit = exit_cond[i] or stop_cond[i] or bars_in_pos >= max_hold or entry_long_cond[i]
            if must_exit:
                exits_short[i] = True
                position = 0
                bars_in_pos = 0
                if entry_long_cond[i]:
                    entries_long[i] = True
                    position = 1
                    bars_in_pos = 0
        else:
            if entry_long_cond[i]:
                entries_long[i] = True
                position = 1
                bars_in_pos = 0
            elif entry_short_cond[i]:
                entries_short[i] = True
                position = -1
                bars_in_pos = 0

    entradas_largo = pd.Series(entries_long, index=idx)
    salidas_largo = pd.Series(exits_long, index=idx)
    entradas_corto = pd.Series(entries_short, index=idx)
    salidas_corto = pd.Series(exits_short, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto