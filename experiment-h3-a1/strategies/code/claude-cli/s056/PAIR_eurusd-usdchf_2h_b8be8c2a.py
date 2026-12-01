import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida_z": (0.0, 0.5, "float"),
    "hold_max": (10, 150, "int"),
    "vol_percentil_min": (5, 30, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida_z, hold_max, vol_percentil_min):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    # spread = log(eurusd) + log(usdchf), aproxima log(eurchf)
    spread = log_a + log_b

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desviacion = spread.rolling(window=ventana, min_periods=ventana).std(ddof=0)

    z = (spread - media) / desviacion.replace(0.0, np.nan)

    # umbral mínimo de desviación (percentil histórico, expandiente, sin mirar al futuro)
    percentil = vol_percentil_min / 100.0
    desv_umbral = desviacion.expanding(min_periods=ventana).quantile(percentil)

    df = pd.DataFrame(index=df_a.index)
    df["spread"] = spread
    df["media"] = media
    df["desviacion"] = desviacion
    df["z"] = z
    df["desv_umbral"] = desv_umbral
    df["desviacion_suficiente"] = desviacion > desv_umbral

    return df


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida_z, hold_max, vol_percentil_min):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_salida_z, hold_max, vol_percentil_min)

    z = ind["z"]
    desv_ok = ind["desviacion_suficiente"].fillna(False)
    valido = z.notna() & desv_ok

    n = len(df_a)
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
            if vi and zi < -umbral_z:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif vi and zi > umbral_z:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0
        elif posicion == 1:
            barras_en_posicion += 1
            salir = (vi and zi >= -umbral_salida_z) or (barras_en_posicion >= hold_max) or (not vi)
            if salir:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            salir = (vi and zi <= umbral_salida_z) or (barras_en_posicion >= hold_max) or (not vi)
            if salir:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto