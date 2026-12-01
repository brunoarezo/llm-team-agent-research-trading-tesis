import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z_entrada": (1.0, 3.0, "float"),
    "umbral_z_salida": (0.1, 1.0, "float"),
    "umbral_z_stop": (2.5, 5.0, "float"),
    "hold_max": (10, 90, "int"),
}


def _spread_zscore(df_a, df_b, ventana):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    sigma = spread.rolling(window=ventana, min_periods=ventana).std()
    z = (spread - media) / sigma
    return spread, media, sigma, z


def indicators(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, umbral_z_stop, hold_max):
    spread, media, sigma, z = _spread_zscore(df_a, df_b, ventana)

    # percentil 20 de la desviacion tipica sobre los ultimos 500 valores (solo pasado)
    sigma_p20 = sigma.rolling(window=500, min_periods=ventana).quantile(0.20)
    filtro_vol = sigma > sigma_p20

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["sigma"] = sigma
    out["zscore"] = z
    out["sigma_p20"] = sigma_p20
    out["filtro_vol"] = filtro_vol
    return out


def generate_signals(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, umbral_z_stop, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, umbral_z_stop, hold_max)
    z = ind["zscore"]
    filtro_vol = ind["filtro_vol"].fillna(False)

    z_valido = z.notna()

    cond_largo_entrada = (z < -umbral_z_entrada) & filtro_vol & z_valido
    cond_corto_entrada = (z > umbral_z_entrada) & filtro_vol & z_valido

    n = len(df_a)
    idx = df_a.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    z_vals = z.values
    cond_largo_vals = cond_largo_entrada.values
    cond_corto_vals = cond_corto_entrada.values

    for i in range(n):
        zi = z_vals[i]
        zi_valida = not np.isnan(zi)

        if posicion == 0:
            if cond_largo_vals[i]:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif cond_corto_vals[i]:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            salir = False
            if zi_valida and abs(zi) < umbral_z_salida:
                salir = True
            elif zi_valida and zi < -umbral_z_stop:
                salir = True
            elif barras_en_pos >= hold_max:
                salir = True
            if salir:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            salir = False
            if zi_valida and abs(zi) < umbral_z_salida:
                salir = True
            elif zi_valida and zi > umbral_z_stop:
                salir = True
            elif barras_en_pos >= hold_max:
                salir = True
            if salir:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto