import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "min_dispersion_pct": (0.1, 0.9, "float"),
    "hold_max": (5, 100, "int"),
}


def _compute(df_a, df_b, ventana, umbral_z, min_dispersion_pct, hold_max):
    # A = usdcad, B = usdjpy. Alineamos por índice para evitar desfases.
    a, b = df_a.align(df_b, join="inner", axis=0)

    log_a = np.log(a["close"])
    log_b = np.log(b["close"])

    mean_a = log_a.rolling(ventana, min_periods=ventana).mean()
    std_a = log_a.rolling(ventana, min_periods=ventana).std()
    mean_b = log_b.rolling(ventana, min_periods=ventana).mean()
    std_b = log_b.rolling(ventana, min_periods=ventana).std()

    z_a = (log_a - mean_a) / std_a
    z_b = (log_b - mean_b) / std_b

    residuo = z_a - z_b

    # Amplitud reciente del residuo: su desviación típica en la misma ventana.
    std_residuo = residuo.rolling(ventana, min_periods=ventana).std()

    # Percentil histórico de esa amplitud (ventana más larga, fija = 3x ventana)
    # para exigir que el residuo esté suficientemente "abierto" antes de operar.
    ventana_disp = ventana * 3
    umbral_dispersion = std_residuo.rolling(
        ventana_disp, min_periods=ventana_disp
    ).quantile(min_dispersion_pct)

    filtro_amplitud = std_residuo >= umbral_dispersion

    out = pd.DataFrame(index=a.index)
    out["log_a"] = log_a
    out["log_b"] = log_b
    out["z_a"] = z_a
    out["z_b"] = z_b
    out["residuo"] = residuo
    out["std_residuo"] = std_residuo
    out["umbral_dispersion"] = umbral_dispersion
    out["filtro_amplitud"] = filtro_amplitud.astype(bool)
    return out


def indicators(df_a, df_b, ventana, umbral_z, min_dispersion_pct, hold_max):
    return _compute(df_a, df_b, ventana, umbral_z, min_dispersion_pct, hold_max)


def generate_signals(df_a, df_b, ventana, umbral_z, min_dispersion_pct, hold_max):
    ind = _compute(df_a, df_b, ventana, umbral_z, min_dispersion_pct, hold_max)
    idx = ind.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    residuo = ind["residuo"].to_numpy()
    filtro = ind["filtro_amplitud"].to_numpy()

    posicion = 0  # 0 = flat, 1 = largo spread (comprar A / vender B), -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        r = residuo[i]
        if math.isnan(r):
            continue
        f = bool(filtro[i])

        if posicion == 0:
            cond_largo = (r < -umbral_z) and f
            cond_corto = (r > umbral_z) and f
            if cond_largo and not cond_corto:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif cond_corto and not cond_largo:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0
        elif posicion == 1:
            barras_en_posicion += 1
            if r >= 0.0 or barras_en_posicion >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            if r <= 0.0 or barras_en_posicion >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto