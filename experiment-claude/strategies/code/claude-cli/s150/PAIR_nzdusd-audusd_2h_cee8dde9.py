import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_z_salida": (0.1, 1.0, "float"),
    "amplitud_min": (0.0005, 0.02, "float"),
    "max_barras": (5, 100, "int"),
}


def _spread_stats(df_a, df_b, ventana):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()
    z = (spread - media) / desv
    amplitud = (spread - media).abs()
    return spread, media, desv, z, amplitud


def indicators(df_a, df_b, ventana, umbral_z, umbral_z_salida, amplitud_min, max_barras):
    spread, media, desv, z, amplitud = _spread_stats(df_a, df_b, ventana)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media_spread"] = media
    out["desv_spread"] = desv
    out["z_score"] = z
    out["amplitud_residuo"] = amplitud
    out["umbral_z"] = umbral_z
    out["umbral_z_salida"] = umbral_z_salida
    out["amplitud_min"] = amplitud_min
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_z_salida, amplitud_min, max_barras):
    spread, media, desv, z, amplitud = _spread_stats(df_a, df_b, ventana)

    valido = z.notna() & amplitud.notna()

    cond_amplitud = amplitud > amplitud_min

    entradas_largo = valido & cond_amplitud & (z < -umbral_z)
    entradas_corto = valido & cond_amplitud & (z > umbral_z)

    # Exclusividad estricta: si por algún borde numérico coincidieran, se descartan ambas.
    conflicto = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~conflicto
    entradas_corto = entradas_corto & ~conflicto

    z_reversion = valido & (z.abs() < umbral_z_salida)

    # Conteo de barras en posición desde la última entrada, sin usar información futura.
    n = len(df_a)
    barras_en_largo = np.zeros(n, dtype=np.int64)
    barras_en_corto = np.zeros(n, dtype=np.int64)
    en_largo_arr = np.zeros(n, dtype=bool)
    en_corto_arr = np.zeros(n, dtype=bool)

    entradas_largo_np = entradas_largo.to_numpy()
    entradas_corto_np = entradas_corto.to_numpy()
    z_reversion_np = z_reversion.to_numpy()

    en_largo = False
    en_corto = False
    contador_largo = 0
    contador_corto = 0

    salidas_largo_np = np.zeros(n, dtype=bool)
    salidas_corto_np = np.zeros(n, dtype=bool)

    for i in range(n):
        # Procesar salidas primero (basadas en estado de la barra anterior)
        if en_largo:
            contador_largo += 1
            if z_reversion_np[i] or contador_largo >= max_barras:
                salidas_largo_np[i] = True
                en_largo = False
                contador_largo = 0

        if en_corto:
            contador_corto += 1
            if z_reversion_np[i] or contador_corto >= max_barras:
                salidas_corto_np[i] = True
                en_corto = False
                contador_corto = 0

        # Procesar entradas (solo si no está ya en esa posición)
        if entradas_largo_np[i] and not en_largo and not en_corto:
            en_largo = True
            contador_largo = 0
        elif entradas_corto_np[i] and not en_corto and not en_largo:
            en_corto = True
            contador_corto = 0

        en_largo_arr[i] = en_largo
        en_corto_arr[i] = en_corto

    # Las entradas efectivas solo se emiten cuando no había posición previa abierta
    # (evita reentradas mientras ya se está dentro del spread).
    en_largo_prev = np.roll(en_largo_arr, 1)
    en_largo_prev[0] = False
    en_corto_prev = np.roll(en_corto_arr, 1)
    en_corto_prev[0] = False

    entradas_largo_final = entradas_largo_np & ~en_largo_prev & ~en_corto_prev
    entradas_corto_final = entradas_corto_np & ~en_corto_prev & ~en_largo_prev

    entradas_largo_out = pd.Series(entradas_largo_final, index=df_a.index).fillna(False)
    salidas_largo_out = pd.Series(salidas_largo_np, index=df_a.index).fillna(False)
    entradas_corto_out = pd.Series(entradas_corto_final, index=df_a.index).fillna(False)
    salidas_corto_out = pd.Series(salidas_corto_np, index=df_a.index).fillna(False)

    return entradas_largo_out, salidas_largo_out, entradas_corto_out, salidas_corto_out