"""
Reversión del spread audusd-nzdusd por z-score en 4h con filtro de dispersión mínima
Tipo: pairs_mean_reversion
Instrumentos: audusd (df_a), nzdusd (df_b)
Timeframe: 4h
"""

import pandas as pd
import numpy as np


PARAM_SPACE = {
    "n_z": (20, 150, "int"),        # ventana para media/desviación del log-spread
    "z_in": (1.0, 3.0, "float"),    # umbral de entrada en z-score
    "z_out": (0.0, 1.5, "float"),   # banda de salida alrededor de 0
    "vol_n": (20, 150, "int"),      # ventana para la mediana de dispersión mínima
    "hold_max": (10, 120, "int"),   # barras máximas en posición
}


def indicators(df_a, df_b, n_z, z_in, z_out, vol_n, hold_max):
    log_spread = np.log(df_a["close"]) - np.log(df_b["close"])

    mean = log_spread.rolling(n_z, min_periods=n_z).mean()
    std = log_spread.rolling(n_z, min_periods=n_z).std(ddof=0)

    zscore = (log_spread - mean) / std.replace(0.0, np.nan)

    disp_median = std.rolling(vol_n, min_periods=vol_n).median()

    df = pd.DataFrame(
        {
            "log_spread": log_spread,
            "mean": mean,
            "std": std,
            "zscore": zscore,
            "disp_median": disp_median,
        },
        index=df_a.index,
    )
    return df


def generate_signals(df_a, df_b, n_z, z_in, z_out, vol_n, hold_max):
    ind = indicators(df_a, df_b, n_z, z_in, z_out, vol_n, hold_max)

    zscore = ind["zscore"]
    std = ind["std"]
    disp_median = ind["disp_median"]

    disp_ok = std > disp_median

    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = zscore.to_numpy()
    disp_vals = disp_ok.to_numpy()

    position = 0  # 0: plano, 1: largo el spread, -1: corto el spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]
        if np.isnan(zi):
            continue

        valid_disp = bool(disp_vals[i]) if not pd.isna(disp_vals[i]) else False

        if position == 0:
            if valid_disp and zi <= -z_in:
                entradas_largo.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif valid_disp and zi >= z_in:
                entradas_corto.iloc[i] = True
                position = -1
                bars_in_pos = 0

        elif position == 1:
            bars_in_pos += 1
            if abs(zi) < z_out or bars_in_pos >= hold_max:
                salidas_largo.iloc[i] = True
                position = 0
                bars_in_pos = 0

        elif position == -1:
            bars_in_pos += 1
            if abs(zi) < z_out or bars_in_pos >= hold_max:
                salidas_corto.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto