import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_window": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "drift_max": (0.1, 1.0, "float"),
    "hold_max": (10, 200, "int"),
}


def _compute_core(df_a, df_b, z_window, drift_max):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b

    media = spread.rolling(window=z_window, min_periods=z_window).mean()
    sigma = spread.rolling(window=z_window, min_periods=z_window).std()
    z = (spread - media) / sigma

    media_larga = spread.rolling(window=3 * z_window, min_periods=3 * z_window).mean()
    drift = (media - media_larga).abs() / sigma
    filtro_no_tendencia = drift < drift_max

    return spread, media, sigma, z, media_larga, drift, filtro_no_tendencia


def indicators(df_a, df_b, z_window, z_entry, z_exit, drift_max, hold_max):
    spread, media, sigma, z, media_larga, drift, filtro_no_tendencia = _compute_core(
        df_a, df_b, z_window, drift_max
    )

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media_spread"] = media
    out["sigma_spread"] = sigma
    out["z"] = z
    out["media_larga_spread"] = media_larga
    out["drift_norm"] = drift
    out["filtro_no_tendencia"] = filtro_no_tendencia
    return out


def generate_signals(df_a, df_b, z_window, z_entry, z_exit, drift_max, hold_max):
    spread, media, sigma, z, media_larga, drift, filtro_no_tendencia = _compute_core(
        df_a, df_b, z_window, drift_max
    )

    valido = z.notna() & filtro_no_tendencia

    entradas_largo = valido & (z < -z_entry)
    entradas_corto = valido & (z > z_entry)

    n = len(df_a)
    entradas_largo_arr = entradas_largo.to_numpy()
    entradas_corto_arr = entradas_corto.to_numpy()
    z_arr = z.to_numpy()

    salidas_largo_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        z_i = z_arr[i]
        z_valido = not np.isnan(z_i)

        if posicion == 1:
            barras_en_pos += 1
            salir = (z_valido and abs(z_i) < z_exit) or (barras_en_pos >= hold_max)
            if salir:
                salidas_largo_arr[i] = True
                posicion = 0
                barras_en_pos = 0
                continue

        elif posicion == -1:
            barras_en_pos += 1
            salir = (z_valido and abs(z_i) < z_exit) or (barras_en_pos >= hold_max)
            if salir:
                salidas_corto_arr[i] = True
                posicion = 0
                barras_en_pos = 0
                continue

        if posicion == 0:
            if entradas_largo_arr[i]:
                posicion = 1
                barras_en_pos = 0
            elif entradas_corto_arr[i]:
                posicion = -1
                barras_en_pos = 0

    entradas_largo_final = entradas_largo & (~entradas_corto) & pd.Series(
        [posicion != posicion for _ in range(0)] or True, index=[]
    ) if False else entradas_largo

    # Las entradas solo son válidas si no hay ya una entrada de signo contrario en la misma barra
    # (mutuamente excluyentes por construcción, ya que z no puede ser simultáneamente
    # menor que -z_entry y mayor que z_entry).
    entradas_largo_final = entradas_largo
    entradas_corto_final = entradas_corto & (~entradas_largo)

    salidas_largo = pd.Series(salidas_largo_arr, index=df_a.index)
    salidas_corto = pd.Series(salidas_corto_arr, index=df_a.index)

    return entradas_largo_final, salidas_largo, entradas_corto_final, salidas_corto