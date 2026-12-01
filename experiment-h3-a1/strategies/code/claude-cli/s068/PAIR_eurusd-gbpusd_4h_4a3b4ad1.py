import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (15, 150, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.5, "float"),
    "hold_max": (5, 60, "int"),
    "z_stop": (2.5, 6.0, "float"),
}


def _nucleo(df_a, df_b, ventana):
    """Calcula ratio, media movil, desviacion, z-score y su filtro de
    volatilidad. Todo causal: solo usa datos hasta la barra actual."""
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a["close"].loc[idx]
    close_b = df_b["close"].loc[idx]

    ratio = np.log(close_a) - np.log(close_b)
    media = ratio.rolling(window=ventana, min_periods=ventana).mean()
    desv = ratio.rolling(window=ventana, min_periods=ventana).std(ddof=0)
    z = (ratio - media) / desv

    # mediana movil (causal) de la desviacion sobre las ultimas 200 barras,
    # usada como filtro de "residuo vivo" (no operar cuando el spread esta muerto)
    desv_mediana = desv.rolling(window=200, min_periods=max(20, ventana)).median()

    return ratio, media, desv, z, desv_mediana


def indicators(df_a, df_b, ventana, z_entrada, z_salida, hold_max, z_stop):
    ratio, media, desv, z, desv_mediana = _nucleo(df_a, df_b, ventana)
    vol_activa = desv > desv_mediana

    out = pd.DataFrame({
        "ratio": ratio,
        "media_ratio": media,
        "desv_ratio": desv,
        "z": z,
        "desv_mediana_200": desv_mediana,
        "vol_activa": vol_activa.astype(float),
    })
    return out


def generate_signals(df_a, df_b, ventana, z_entrada, z_salida, hold_max, z_stop):
    ratio, media, desv, z, desv_mediana = _nucleo(df_a, df_b, ventana)
    idx = z.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    desv_vals = desv.to_numpy()
    desv_med_vals = desv_mediana.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0
    z_prev = np.nan

    for i in range(n):
        z_now = z_vals[i]

        if np.isnan(z_now):
            z_prev = z_now
            continue

        vol_ok = (not np.isnan(desv_vals[i])) and (not np.isnan(desv_med_vals[i])) \
            and (desv_vals[i] > desv_med_vals[i])

        salio_este_bar = False

        # --- gestion de salida si hay posicion abierta ---
        if posicion != 0:
            barras_en_pos += 1
            salir = (abs(z_now) < z_salida) or (barras_en_pos >= hold_max) or (abs(z_now) > z_stop)
            if salir:
                if posicion == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
                salio_este_bar = True

        # --- evaluacion de entrada solo si estamos planos y no acabamos de salir ---
        if posicion == 0 and not salio_este_bar and not np.isnan(z_prev):
            cruce_abajo = (z_prev >= -z_entrada) and (z_now < -z_entrada)
            cruce_arriba = (z_prev <= z_entrada) and (z_now > z_entrada)

            if cruce_abajo and vol_ok:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif cruce_arriba and vol_ok:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0

        z_prev = z_now

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto