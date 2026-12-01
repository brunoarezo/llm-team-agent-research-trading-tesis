import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_z": (40, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "barras_impulso": (2, 10, "int"),
    "umbral_impulso": (0.5, 3.0, "float"),
    "max_barras": (10, 80, "int"),
}


def indicators(df_a, df_b, ventana_z, umbral_z, barras_impulso, umbral_impulso, max_barras):
    ventana_z = int(ventana_z)
    barras_impulso = int(barras_impulso)

    log_ratio = np.log(df_a["close"] / df_b["close"])

    media = log_ratio.rolling(window=ventana_z, min_periods=ventana_z).mean()
    std = log_ratio.rolling(window=ventana_z, min_periods=ventana_z).std()
    zscore = (log_ratio - media) / std

    # cambio del log-ratio en las ultimas barras_impulso barras (dislocacion rapida),
    # normalizado por su propia desviacion tipica historica (sin mirar al futuro)
    impulso = log_ratio.diff(barras_impulso)
    impulso_std = impulso.rolling(window=ventana_z, min_periods=ventana_z).std()
    impulso_z = impulso / impulso_std

    out = pd.DataFrame(
        {
            "log_ratio": log_ratio,
            "media": media,
            "std": std,
            "zscore": zscore,
            "impulso": impulso,
            "impulso_std": impulso_std,
            "impulso_z": impulso_z,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, ventana_z, umbral_z, barras_impulso, umbral_impulso, max_barras):
    max_barras = int(max_barras)

    ind = indicators(df_a, df_b, ventana_z, umbral_z, barras_impulso, umbral_impulso, max_barras)
    z_vals = ind["zscore"].to_numpy()
    imp_vals = ind["impulso_z"].to_numpy()

    idx = df_a.index
    n = len(idx)

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    banda_salida = 0.25
    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        z = z_vals[i]
        imp = imp_vals[i]

        if np.isnan(z) or np.isnan(imp):
            continue

        if posicion == 0:
            if z < -umbral_z and imp < -umbral_impulso:
                entradas_largo[i] = True
                posicion = 1
                barras_en_pos = 0
            elif z > umbral_z and imp > umbral_impulso:
                entradas_corto[i] = True
                posicion = -1
                barras_en_pos = 0
        else:
            barras_en_pos += 1
            if posicion == 1:
                if abs(z) <= banda_salida or barras_en_pos >= max_barras:
                    salidas_largo[i] = True
                    posicion = 0
                    barras_en_pos = 0
            elif posicion == -1:
                if abs(z) <= banda_salida or barras_en_pos >= max_barras:
                    salidas_corto[i] = True
                    posicion = 0
                    barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto