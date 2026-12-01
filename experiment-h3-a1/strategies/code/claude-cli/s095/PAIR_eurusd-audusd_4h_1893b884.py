import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada_z": (1.0, 3.0, "float"),
    "umbral_salida_z": (0.1, 1.0, "float"),
    "hold_max": (10, 120, "int"),
    "percentil_min_vol": (5, 40, "int"),
}


def indicators(df_a, df_b, ventana, umbral_entrada_z, umbral_salida_z, hold_max, percentil_min_vol):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    spread = log_a - log_b
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std(ddof=0)

    z = (spread - media) / desv

    # Percentil móvil de la desviación típica sobre las últimas 250 barras
    # (usando solo información pasada, sin mirar hacia adelante).
    umbral_desv = desv.rolling(window=250, min_periods=ventana).quantile(
        percentil_min_vol / 100.0
    )

    desv_activa = desv > umbral_desv

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media_spread"] = media
    out["desv_spread"] = desv
    out["z"] = z
    out["umbral_desv"] = umbral_desv
    out["desv_activa"] = desv_activa

    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada_z, umbral_salida_z, hold_max, percentil_min_vol):
    ind = indicators(
        df_a, df_b, ventana, umbral_entrada_z, umbral_salida_z, hold_max, percentil_min_vol
    )

    z = ind["z"]
    desv_activa = ind["desv_activa"]
    valido = z.notna() & desv_activa

    n = len(z)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    z_vals = z.values
    valido_vals = valido.values

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        zi = z_vals[i]
        vi = valido_vals[i]

        if posicion == 0:
            if not vi:
                continue
            if zi < -umbral_entrada_z:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif zi > umbral_entrada_z:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            salir = False

            if vi:
                if posicion == 1 and abs(zi) < umbral_salida_z:
                    salir = True
                elif posicion == -1 and abs(zi) < umbral_salida_z:
                    salir = True

            if not salir and barras_en_posicion >= hold_max:
                salir = True

            if salir:
                if posicion == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto