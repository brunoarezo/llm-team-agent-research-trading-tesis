import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "z_win": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.0, "float"),
    "hold_bars": (10, 150, "int"),
    "vol_cap": (1.2, 4.0, "float"),
}


def _spread_and_zscore(df_a, df_b, z_win):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b
    mean = spread.rolling(z_win, min_periods=z_win).mean()
    std = spread.rolling(z_win, min_periods=z_win).std()
    zscore = (spread - mean) / std.replace(0.0, np.nan)
    return spread, mean, std, zscore


def indicators(df_a, df_b, z_win, z_in, z_out, hold_bars, vol_cap):
    spread, mean, std, zscore = _spread_and_zscore(df_a, df_b, z_win)

    # Régimen de volatilidad del spread: std actual (sobre z_win) vs mediana
    # de las últimas 500 barras de esa misma std, calculada solo con datos pasados.
    std_median_500 = std.rolling(500, min_periods=z_win).median()
    vol_ratio = std / std_median_500.replace(0.0, np.nan)

    # Ventana horaria de solape Londres-Nueva York fija (12:00-16:00 UTC),
    # sin parámetro libre adicional para no exceder el límite de 5.
    hour = df_a.index.hour
    in_session = pd.Series((hour >= 12) & (hour < 16), index=df_a.index)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["mean"] = mean
    out["std"] = std
    out["zscore"] = zscore
    out["std_median_500"] = std_median_500
    out["vol_ratio"] = vol_ratio
    out["in_session"] = in_session
    return out


def generate_signals(df_a, df_b, z_win, z_in, z_out, hold_bars, vol_cap):
    ind = indicators(df_a, df_b, z_win, z_in, z_out, hold_bars, vol_cap)
    z = ind["zscore"]
    vol_ratio = ind["vol_ratio"]
    in_session = ind["in_session"]

    valid = z.notna() & vol_ratio.notna()
    regime_ok = valid & (vol_ratio <= vol_cap) & in_session

    z_stop = z_in + 1.5  # dislocación no mecánica: umbral de invalidación por encima de la entrada

    entradas_largo = regime_ok & (z < -z_in)
    entradas_corto = regime_ok & (z > z_in)

    # Salidas por reversión (|z| < z_out) o por dislocación excesiva (|z| > z_stop),
    # sin depender de datos futuros: solo del valor de z en la barra actual.
    salida_largo_condicion = valid & ((z > -z_out) | (z < -z_stop))
    salida_corto_condicion = valid & ((z < z_out) | (z > z_stop))

    n = len(df_a)
    idx = df_a.index
    entradas_largo_arr = entradas_largo.to_numpy()
    entradas_corto_arr = entradas_corto.to_numpy()
    salida_largo_cond_arr = salida_largo_condicion.to_numpy()
    salida_corto_cond_arr = salida_corto_condicion.to_numpy()

    salidas_largo_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)
    entradas_largo_final = np.zeros(n, dtype=bool)
    entradas_corto_final = np.zeros(n, dtype=bool)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        if position == 1:
            bars_in_pos += 1
            if salida_largo_cond_arr[i] or bars_in_pos >= hold_bars:
                salidas_largo_arr[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if salida_corto_cond_arr[i] or bars_in_pos >= hold_bars:
                salidas_corto_arr[i] = True
                position = 0
                bars_in_pos = 0

        if position == 0:
            if entradas_largo_arr[i]:
                entradas_largo_final[i] = True
                position = 1
                bars_in_pos = 0
            elif entradas_corto_arr[i]:
                entradas_corto_final[i] = True
                position = -1
                bars_in_pos = 0

    entradas_largo_out = pd.Series(entradas_largo_final, index=idx)
    salidas_largo_out = pd.Series(salidas_largo_arr, index=idx)
    entradas_corto_out = pd.Series(entradas_corto_final, index=idx)
    salidas_corto_out = pd.Series(salidas_corto_arr, index=idx)

    return entradas_largo_out, salidas_largo_out, entradas_corto_out, salidas_corto_out