import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (40, 200, "int"),          # tamaño de la ventana para media/desviación del spread
    "umbral_z": (1.0, 3.0, "float"),      # |z| a partir del cual se considera el spread barato/caro
    "umbral_salida": (0.0, 1.0, "float"), # |z| por debajo del cual se considera que revirtió
    "hold_max": (24, 240, "int"),         # barras máximas en posición sin convergencia
}


def _zscore(df_a, df_b, ventana):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()
    z = (spread - media) / desv.replace(0.0, np.nan)
    return spread, media, desv, z


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max):
    spread, media, desv, z = _zscore(df_a, df_b, ventana)
    out = pd.DataFrame(
        {
            "spread": spread,
            "media_spread": media,
            "desv_spread": desv,
            "zscore": z,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max):
    _, _, _, z = _zscore(df_a, df_b, ventana)

    idx = df_a.index
    n = len(idx)

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    z_vals = z.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            continue

        salio_este_bar = False

        # Gestión de salidas primero, sobre la posición vigente
        if posicion == 1:
            barras_en_pos += 1
            if zi >= -umbral_salida or barras_en_pos >= hold_max:
                salidas_largo[i] = True
                posicion = 0
                barras_en_pos = 0
                salio_este_bar = True
        elif posicion == -1:
            barras_en_pos += 1
            if zi <= umbral_salida or barras_en_pos >= hold_max:
                salidas_corto[i] = True
                posicion = 0
                barras_en_pos = 0
                salio_este_bar = True

        # Entradas solo si estamos planos (recién salidos o ya planos antes)
        if posicion == 0 and not salio_este_bar:
            if zi < -umbral_z:
                entradas_largo[i] = True
                posicion = 1
                barras_en_pos = 0
            elif zi > umbral_z:
                entradas_corto[i] = True
                posicion = -1
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto