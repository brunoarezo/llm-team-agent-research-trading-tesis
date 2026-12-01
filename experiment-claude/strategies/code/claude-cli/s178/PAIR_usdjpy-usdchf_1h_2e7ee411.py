import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (10, 100, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.5, "float"),
    "hold_max": (24, 240, "int"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max):
    """
    df_a = usdjpy, df_b = usdchf.
    Calcula el log-cociente (spread) entre ambos refugios frente al USD,
    su z-score sobre 'ventana' barras cerradas, y un filtro de dispersión
    que exige que la volatilidad reciente del spread esté por encima de
    su propia mediana de las últimas 4*ventana barras (evita operar en
    regímenes comprimidos).
    """
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    spread = log_a - log_b
    media = spread.rolling(ventana).mean()
    desv = spread.rolling(ventana).std()
    z = (spread - media) / desv

    ventana_disp = 4 * ventana
    desv_mediana = desv.rolling(ventana_disp).median()
    filtro_dispersion = (desv > desv_mediana).fillna(False)

    out = pd.DataFrame(
        {
            "spread": spread,
            "media": media,
            "desv": desv,
            "z": z,
            "desv_mediana": desv_mediana,
            "filtro_dispersion": filtro_dispersion,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max)

    z = ind["z"].values
    filtro = ind["filtro_dispersion"].values
    idx = ind.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    position = 0  # 0 = plano, 1 = largo spread (compra A, vende B), -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        zi = z[i]

        if np.isnan(zi):
            if position != 0:
                bars_in_pos += 1
            continue

        if position == 0:
            if zi < -umbral_entrada and filtro[i]:
                entradas_largo.iat[i] = True
                position = 1
                bars_in_pos = 0
            elif zi > umbral_entrada and filtro[i]:
                entradas_corto.iat[i] = True
                position = -1
                bars_in_pos = 0

        elif position == 1:
            bars_in_pos += 1
            if abs(zi) < umbral_salida or bars_in_pos >= hold_max:
                salidas_largo.iat[i] = True
                position = 0
                bars_in_pos = 0

        elif position == -1:
            bars_in_pos += 1
            if abs(zi) < umbral_salida or bars_in_pos >= hold_max:
                salidas_corto.iat[i] = True
                position = 0
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto