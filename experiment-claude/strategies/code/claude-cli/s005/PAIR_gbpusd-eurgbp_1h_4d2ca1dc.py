import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana_momentum": (24, 96, "int"),
    "ventana_zscore": (100, 400, "int"),
    "umbral_entrada": (1.2, 3.0, "float"),
    "umbral_salida_regimen": (2.8, 4.5, "float"),
    "max_barras_en_posicion": (24, 120, "int"),
}


def indicators(df_a, df_b, ventana_momentum, ventana_zscore, umbral_entrada,
                umbral_salida_regimen, max_barras_en_posicion):
    ventana_momentum = int(ventana_momentum)
    ventana_zscore = int(ventana_zscore)

    close_a = df_a["close"].astype(float)
    close_b = df_b["close"].astype(float)

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    # Retornos log acumulados sobre las ultimas M barras (sin datos futuros:
    # solo usa el valor actual y el de M barras atras).
    ret_acum_a = log_a - log_a.shift(ventana_momentum)
    ret_acum_b = log_b - log_b.shift(ventana_momentum)

    # gbpusd = A (libra numerador), eurgbp = B (libra denominador).
    # Exposicion neta a libra: sube gbpusd y baja eurgbp cuando la libra sube.
    spread = ret_acum_a - ret_acum_b

    media = spread.rolling(window=ventana_zscore, min_periods=ventana_zscore).mean()
    desvio = spread.rolling(window=ventana_zscore, min_periods=ventana_zscore).std(ddof=0)

    zscore = (spread - media) / desvio.replace(0.0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["ret_acum_a"] = ret_acum_a
    out["ret_acum_b"] = ret_acum_b
    out["spread"] = spread
    out["media"] = media
    out["desvio"] = desvio
    out["zscore"] = zscore
    return out


def generate_signals(df_a, df_b, ventana_momentum, ventana_zscore, umbral_entrada,
                      umbral_salida_regimen, max_barras_en_posicion):
    max_barras_en_posicion = int(max_barras_en_posicion)

    ind = indicators(df_a, df_b, ventana_momentum, ventana_zscore, umbral_entrada,
                      umbral_salida_regimen, max_barras_en_posicion)
    z = ind["zscore"]

    n = len(df_a.index)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    z_vals = z.values

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        zi = z_vals[i]

        if not np.isfinite(zi):
            barras_en_posicion = barras_en_posicion + 1 if posicion != 0 else 0
            continue

        if posicion == 0:
            if zi < -umbral_entrada:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif zi > umbral_entrada:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0
        elif posicion == 1:
            barras_en_posicion += 1
            if zi >= 0.0 or abs(zi) > umbral_salida_regimen or barras_en_posicion >= max_barras_en_posicion:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            if zi <= 0.0 or abs(zi) > umbral_salida_regimen or barras_en_posicion >= max_barras_en_posicion:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto