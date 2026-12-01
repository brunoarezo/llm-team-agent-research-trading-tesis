import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (10, 120, "int"),        # lookback para la media/desv. del log-ratio
    "entry_z": (1.0, 3.0, "float"),     # umbral de |z| para abrir el spread
    "exit_z": (0.0, 1.5, "float"),      # umbral de |z| para cerrar por reversión
    "hold_max": (10, 200, "int"),       # barras máximas en posición antes de forzar salida
    "std_window": (200, 800, "int"),    # ventana para la mediana móvil de la desviación
}


def _aligned_log_ratio(df_a, df_b):
    idx = df_a.index.intersection(df_b.index).sort_values()
    close_a = df_a.loc[idx, "close"].astype(float)
    close_b = df_b.loc[idx, "close"].astype(float)
    log_ratio = np.log(close_a) - np.log(close_b)
    return idx, log_ratio


def indicators(df_a, df_b, ventana, entry_z, exit_z, hold_max, std_window):
    idx, log_ratio = _aligned_log_ratio(df_a, df_b)

    ratio_mean = log_ratio.rolling(ventana, min_periods=ventana).mean()
    ratio_std = log_ratio.rolling(ventana, min_periods=ventana).std()
    z = (log_ratio - ratio_mean) / ratio_std

    std_median = ratio_std.rolling(std_window, min_periods=std_window).median()
    vol_filter = ratio_std > std_median

    out = pd.DataFrame(
        {
            "log_ratio": log_ratio,
            "ratio_mean": ratio_mean,
            "ratio_std": ratio_std,
            "z": z,
            "std_median": std_median,
            "vol_filter": vol_filter.astype(float),
            "entry_z": entry_z,
            "exit_z": exit_z,
            "hold_max": hold_max,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, ventana, entry_z, exit_z, hold_max, std_window):
    idx, log_ratio = _aligned_log_ratio(df_a, df_b)

    ratio_mean = log_ratio.rolling(ventana, min_periods=ventana).mean()
    ratio_std = log_ratio.rolling(ventana, min_periods=ventana).std()
    z = (log_ratio - ratio_mean) / ratio_std
    std_median = ratio_std.rolling(std_window, min_periods=std_window).median()
    vol_filter = ratio_std > std_median

    n = len(idx)
    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    z_vals = z.to_numpy()
    filt_vals = vol_filter.to_numpy()

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for t in range(n):
        zt = z_vals[t]
        ft = filt_vals[t]

        if np.isnan(zt):
            continue

        if position == 0:
            if ft and zt < -entry_z:
                entradas_largo[t] = True
                position = 1
                bars_in_pos = 0
            elif ft and zt > entry_z:
                entradas_corto[t] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if abs(zt) < exit_z or bars_in_pos >= hold_max:
                salidas_largo[t] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if abs(zt) < exit_z or bars_in_pos >= hold_max:
                salidas_corto[t] = True
                position = 0
                bars_in_pos = 0

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto