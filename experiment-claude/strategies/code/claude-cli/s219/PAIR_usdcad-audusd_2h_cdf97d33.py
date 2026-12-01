import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z_entrada": (1.0, 3.0, "float"),
    "umbral_z_salida": (0.1, 1.5, "float"),
    "hold_max": (10, 200, "int"),
}


def _spread_zscore(df_a, df_b, ventana):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    media_a = log_a.rolling(window=ventana, min_periods=ventana).mean()
    std_a = log_a.rolling(window=ventana, min_periods=ventana).std(ddof=0)
    media_b = log_b.rolling(window=ventana, min_periods=ventana).mean()
    std_b = log_b.rolling(window=ventana, min_periods=ventana).std(ddof=0)

    norm_a = (log_a - media_a) / std_a.replace(0.0, np.nan)
    norm_b = (log_b - media_b) / std_b.replace(0.0, np.nan)

    spread = norm_a - norm_b

    media_spread = spread.rolling(window=ventana, min_periods=ventana).mean()
    std_spread = spread.rolling(window=ventana, min_periods=ventana).std(ddof=0)

    zscore = (spread - media_spread) / std_spread.replace(0.0, np.nan)

    return norm_a, norm_b, spread, media_spread, std_spread, zscore


def indicators(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, hold_max):
    idx = df_a.index.intersection(df_b.index)
    df_a = df_a.loc[idx]
    df_b = df_b.loc[idx]

    norm_a, norm_b, spread, media_spread, std_spread, zscore = _spread_zscore(
        df_a, df_b, ventana
    )

    out = pd.DataFrame(index=idx)
    out["log_norm_a"] = norm_a
    out["log_norm_b"] = norm_b
    out["spread"] = spread
    out["media_spread"] = media_spread
    out["std_spread"] = std_spread
    out["zscore"] = zscore
    out["umbral_entrada_sup"] = umbral_z_entrada
    out["umbral_entrada_inf"] = -umbral_z_entrada
    out["umbral_salida"] = umbral_z_salida
    return out


def generate_signals(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, hold_max):
    idx = df_a.index.intersection(df_b.index)
    df_a = df_a.loc[idx]
    df_b = df_b.loc[idx]

    _, _, _, _, _, zscore = _spread_zscore(df_a, df_b, ventana)

    z = zscore
    z_prev = z.shift(1)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    valido = z.notna() & z_prev.notna()

    # Entrada en largo del spread: z cae por debajo de -umbral_z_entrada
    entradas_largo = valido & (z < -umbral_z_entrada)

    # Entrada en corto del spread: z supera +umbral_z_entrada
    entradas_corto = valido & (z > umbral_z_entrada)

    # Asegurar exclusión mutua (por construcción no pueden coincidir,
    # pero se fuerza explícitamente por robustez numérica)
    solapadas = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~solapadas
    entradas_corto = entradas_corto & ~solapadas

    # Salida por reversión: cruce de la banda de salida hacia cero.
    # Para el largo (z negativo): salir cuando z cruza hacia arriba -umbral_z_salida
    cruce_salida_largo = valido & (z_prev < -umbral_z_salida) & (z >= -umbral_z_salida)
    # Para el corto (z positivo): salir cuando z cruza hacia abajo +umbral_z_salida
    cruce_salida_corto = valido & (z_prev > umbral_z_salida) & (z <= umbral_z_salida)

    salidas_largo = cruce_salida_largo
    salidas_corto = cruce_salida_corto

    # Salida por tiempo máximo de tenencia (hold_max barras), simulando el
    # conteo de barras desde la última entrada usando solo información pasada.
    barras_en_largo = 0
    barras_en_corto = 0
    en_largo = False
    en_corto = False

    salidas_largo_time = pd.Series(False, index=idx)
    salidas_corto_time = pd.Series(False, index=idx)

    for i, ts in enumerate(idx):
        if en_largo:
            barras_en_largo += 1
            if salidas_largo.iat[i] or barras_en_largo >= hold_max:
                if not salidas_largo.iat[i]:
                    salidas_largo_time.iat[i] = True
                en_largo = False
                barras_en_largo = 0
        if en_corto:
            barras_en_corto += 1
            if salidas_corto.iat[i] or barras_en_corto >= hold_max:
                if not salidas_corto.iat[i]:
                    salidas_corto_time.iat[i] = True
                en_corto = False
                barras_en_corto = 0

        if not en_largo and not en_corto:
            if entradas_largo.iat[i]:
                en_largo = True
                barras_en_largo = 0
            elif entradas_corto.iat[i]:
                en_corto = True
                barras_en_corto = 0

    salidas_largo = salidas_largo | salidas_largo_time
    salidas_corto = salidas_corto | salidas_corto_time

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto