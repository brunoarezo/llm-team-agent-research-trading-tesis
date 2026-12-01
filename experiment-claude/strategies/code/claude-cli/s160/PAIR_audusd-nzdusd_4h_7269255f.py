import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 150, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.5, "float"),
    "hold_max": (10, 120, "int"),
    "vol_filter_window": (100, 400, "int"),
}


def indicators(df_a, df_b, ventana, z_entry, z_exit, hold_max, vol_filter_window):
    # df_a = audusd, df_b = nzdusd
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    log_ratio = np.log(close_a) - np.log(close_b)

    mean_lr = log_ratio.rolling(window=ventana, min_periods=ventana).mean()
    std_lr = log_ratio.rolling(window=ventana, min_periods=ventana).std()
    std_lr_safe = std_lr.replace(0.0, np.nan)

    z = (log_ratio - mean_lr) / std_lr_safe

    # mediana histórica (trailing) de la volatilidad del spread, para detectar
    # dislocación activa (std actual por encima de su propio comportamiento típico)
    vol_median = std_lr.rolling(window=vol_filter_window, min_periods=vol_filter_window).median()
    vol_dislocation = std_lr > vol_median

    out = pd.DataFrame(index=idx)
    out["log_ratio"] = log_ratio
    out["mean_lr"] = mean_lr
    out["std_lr"] = std_lr
    out["z"] = z
    out["vol_median"] = vol_median
    out["vol_dislocation"] = vol_dislocation.astype(float)

    return out


def generate_signals(df_a, df_b, ventana, z_entry, z_exit, hold_max, vol_filter_window):
    ind = indicators(df_a, df_b, ventana, z_entry, z_exit, hold_max, vol_filter_window)

    z = ind["z"].to_numpy()
    vol_ok = ind["vol_dislocation"].to_numpy()
    n = len(z)

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    position = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    bars_in_pos = 0

    for i in range(n):
        zi = z[i]
        filtro_activo = bool(vol_ok[i]) if not np.isnan(vol_ok[i]) else False
        zi_valid = not np.isnan(zi)

        if position == 0:
            if zi_valid and filtro_activo:
                if zi < -z_entry:
                    entradas_largo[i] = True
                    position = 1
                    bars_in_pos = 0
                elif zi > z_entry:
                    entradas_corto[i] = True
                    position = -1
                    bars_in_pos = 0
        else:
            bars_in_pos += 1
            exit_now = (zi_valid and abs(zi) < z_exit) or (bars_in_pos >= hold_max)
            if exit_now:
                if position == 1:
                    salidas_largo[i] = True
                else:
                    salidas_corto[i] = True
                position = 0
                bars_in_pos = 0

    idx = ind.index
    return (
        pd.Series(entradas_largo, index=idx),
        pd.Series(salidas_largo, index=idx),
        pd.Series(entradas_corto, index=idx),
        pd.Series(salidas_corto, index=idx),
    )