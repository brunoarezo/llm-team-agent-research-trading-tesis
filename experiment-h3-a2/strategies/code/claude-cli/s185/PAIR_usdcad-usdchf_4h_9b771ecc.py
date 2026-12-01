import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),      # ventana para media/desviación del spread (z-score)
    "umbral_z": (1.0, 3.0, "float"),  # umbral de entrada en desviaciones estándar
    "z_exit": (0.0, 1.5, "float"),    # umbral de salida (cercanía a la media)
    "hold_max": (5, 60, "int"),       # nº máximo de barras en posición
    "vol_n": (50, 300, "int"),        # ventana para la mediana histórica de volatilidad del spread
}


def indicators(df_a, df_b, ventana, umbral_z, z_exit, hold_max, vol_n):
    # Spread en log-cociente entre las dos divisas comunes en dólar
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()
    zscore = (spread - media) / desv

    # Filtro de volatilidad: la desviación actual del spread debe superar
    # su propia mediana histórica (rolling, sin usar datos futuros)
    vol_mediana = desv.rolling(window=vol_n, min_periods=vol_n).median()
    filtro_vol = desv > vol_mediana

    df = pd.DataFrame(
        {
            "spread": spread,
            "media": media,
            "desv": desv,
            "zscore": zscore,
            "vol_mediana": vol_mediana,
            "filtro_vol": filtro_vol,
        },
        index=df_a.index,
    )
    return df


def generate_signals(df_a, df_b, ventana, umbral_z, z_exit, hold_max, vol_n):
    ind = indicators(df_a, df_b, ventana, umbral_z, z_exit, hold_max, vol_n)

    z = ind["zscore"]
    filtro_vol = ind["filtro_vol"]

    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    vol_vals = filtro_vol.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            continue

        voli = bool(vol_vals[i])

        if posicion == 0:
            if voli and zi < -umbral_z:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif voli and zi > umbral_z:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0

        elif posicion == 1:
            barras_en_pos += 1
            if zi >= -z_exit or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

        elif posicion == -1:
            barras_en_pos += 1
            if zi <= z_exit or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto