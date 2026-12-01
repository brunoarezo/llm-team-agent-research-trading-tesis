import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (10, 120, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.5, "float"),
    "hold_max": (5, 100, "int"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b

    media = spread.rolling(ventana, min_periods=ventana).mean()
    sigma = spread.rolling(ventana, min_periods=ventana).std(ddof=0)
    z = (spread - media) / sigma

    out = pd.DataFrame(
        {
            "spread": spread,
            "media_spread": media,
            "sigma_spread": sigma,
            "z_score": z,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max)
    z = ind["z_score"]
    idx = z.index
    n = len(z)
    z_vals = z.values

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]
        if np.isnan(zi):
            continue

        if position == 0:
            if i > 0 and not np.isnan(z_vals[i - 1]):
                prev = z_vals[i - 1]
                cruza_abajo = prev >= -umbral_entrada and zi < -umbral_entrada
                cruza_arriba = prev <= umbral_entrada and zi > umbral_entrada
            else:
                cruza_abajo = zi < -umbral_entrada
                cruza_arriba = zi > umbral_entrada

            if cruza_abajo and not cruza_arriba:
                entradas_largo.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif cruza_arriba and not cruza_abajo:
                entradas_corto.iloc[i] = True
                position = -1
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            debe_salir = abs(zi) < umbral_salida or bars_in_pos >= hold_max
            if debe_salir:
                if position == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto