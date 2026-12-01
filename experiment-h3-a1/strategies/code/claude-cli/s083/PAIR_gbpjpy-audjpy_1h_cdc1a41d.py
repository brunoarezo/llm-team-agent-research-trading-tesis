import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "z_win": (20, 200, "int"),      # ventana para media/desviación del residuo y z-score
    "z_in": (1.0, 3.0, "float"),    # umbral de entrada en desviaciones típicas del z-score
    "comp_n": (5, 60, "int"),       # ventana corta para medir la desviación reciente del residuo
    "comp_pct": (5.0, 50.0, "float"),  # percentil máximo (cuartil bajo) que debe marcar esa desviación corta
    "hold_max": (5, 100, "int"),    # barras máximas en posición antes de forzar la salida
}


def _percentile_rank_last(x):
    # posición porcentual (0-100) del último valor de la ventana dentro de la propia ventana
    current = x[-1]
    if np.isnan(current):
        return np.nan
    valid = x[~np.isnan(x)]
    if valid.size == 0:
        return np.nan
    return (valid <= current).mean() * 100.0


def indicators(df_a, df_b, z_win, z_in, comp_n, comp_pct, hold_max):
    idx = df_a.index.intersection(df_b.index).sort_values()
    close_a = df_a["close"].reindex(idx)
    close_b = df_b["close"].reindex(idx)

    residual = np.log(close_a) - np.log(close_b)
    resid_mean = residual.rolling(z_win, min_periods=z_win).mean()
    resid_std = residual.rolling(z_win, min_periods=z_win).std()
    zscore = (residual - resid_mean) / resid_std

    comp_std = residual.rolling(comp_n, min_periods=comp_n).std()
    comp_pctile = comp_std.rolling(z_win, min_periods=z_win).apply(
        _percentile_rank_last, raw=True
    )

    out = pd.DataFrame(
        {
            "residual": residual,
            "resid_mean": resid_mean,
            "resid_std": resid_std,
            "zscore": zscore,
            "comp_std": comp_std,
            "comp_pctile": comp_pctile,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, z_win, z_in, comp_n, comp_pct, hold_max):
    ind = indicators(df_a, df_b, z_win, z_in, comp_n, comp_pct, hold_max)
    idx = ind.index
    n = len(idx)

    zscore = ind["zscore"].to_numpy()
    comp_pctile = ind["comp_pctile"].to_numpy()

    long_entry = np.zeros(n, dtype=bool)
    long_exit = np.zeros(n, dtype=bool)
    short_entry = np.zeros(n, dtype=bool)
    short_exit = np.zeros(n, dtype=bool)

    position = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    bars_in_pos = 0

    for i in range(n):
        z_i = zscore[i]
        comp_i = comp_pctile[i]

        if math.isnan(z_i) or math.isnan(comp_i):
            continue

        if position == 0:
            compressed = comp_i < comp_pct
            cheap = compressed and (z_i < -z_in)
            expensive = compressed and (z_i > z_in)
            if cheap:
                long_entry[i] = True
                position = 1
                bars_in_pos = 0
            elif expensive:
                short_entry[i] = True
                position = -1
                bars_in_pos = 0

        elif position == 1:
            bars_in_pos += 1
            if z_i >= 0.0 or bars_in_pos >= hold_max:
                long_exit[i] = True
                position = 0
                bars_in_pos = 0

        elif position == -1:
            bars_in_pos += 1
            if z_i <= 0.0 or bars_in_pos >= hold_max:
                short_exit[i] = True
                position = 0
                bars_in_pos = 0

    entradas_largo = pd.Series(long_entry, index=idx, name="entradas_largo")
    salidas_largo = pd.Series(long_exit, index=idx, name="salidas_largo")
    entradas_corto = pd.Series(short_entry, index=idx, name="entradas_corto")
    salidas_corto = pd.Series(short_exit, index=idx, name="salidas_corto")

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto