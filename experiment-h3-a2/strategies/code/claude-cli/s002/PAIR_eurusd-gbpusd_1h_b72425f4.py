import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (40, 200, "int"),
    "umbral_entrada": (1.2, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "max_barras": (20, 120, "int"),
    "umbral_stop": (3.0, 6.0, "float"),
}


def _zscore(df_a, df_b, ventana):
    log_spread = np.log(df_a["close"]) - np.log(df_b["close"])
    media = log_spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = log_spread.rolling(window=ventana, min_periods=ventana).std()
    z = (log_spread - media) / desv
    return log_spread, media, desv, z


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, max_barras, umbral_stop):
    log_spread, media, desv, z = _zscore(df_a, df_b, ventana)
    out = pd.DataFrame(
        {
            "log_spread": log_spread,
            "spread_media": media,
            "spread_desv": desv,
            "zscore": z,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, max_barras, umbral_stop):
    _, _, _, z = _zscore(df_a, df_b, ventana)
    idx = df_a.index
    n = len(idx)

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    z_vals = z.to_numpy()

    pos = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        if np.isnan(zi):
            continue

        if pos == 0:
            if zi < -umbral_entrada:
                entradas_largo[i] = True
                pos = 1
                barras_en_pos = 0
            elif zi > umbral_entrada:
                entradas_corto[i] = True
                pos = -1
                barras_en_pos = 0
        else:
            barras_en_pos += 1
            debe_salir = (
                abs(zi) < umbral_salida
                or barras_en_pos >= max_barras
                or abs(zi) > umbral_stop
            )
            if debe_salir:
                if pos == 1:
                    salidas_largo[i] = True
                else:
                    salidas_corto[i] = True
                pos = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto