import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "n_max": (10, 200, "int"),
}


def _spread_zscore(df_a, df_b, ventana):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    s = log_a + log_b

    media = s.rolling(ventana, min_periods=ventana).mean()
    desv = s.rolling(ventana, min_periods=ventana).std()

    desv_min = 1e-8
    desv_segura = desv.where(desv > desv_min, np.nan)

    z = (s - media) / desv_segura

    desv_mediana = desv.rolling(ventana, min_periods=ventana).median()
    desv_activa = desv > desv_mediana

    return s, media, desv, z, desv_activa


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida, n_max):
    s, media, desv, z, desv_activa = _spread_zscore(df_a, df_b, ventana)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = s
    out["media_spread"] = media
    out["desv_spread"] = desv
    out["desv_mediana"] = desv.rolling(ventana, min_periods=ventana).median()
    out["desv_activa"] = desv_activa.astype(float)
    out["z"] = z
    out["umbral_z"] = umbral_z
    out["umbral_salida"] = umbral_salida
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida, n_max):
    s, media, desv, z, desv_activa = _spread_zscore(df_a, df_b, ventana)

    z_valido = z.notna() & desv_activa

    spread_barato = z_valido & (z < -umbral_z)
    spread_caro = z_valido & (z > umbral_z)

    cerca_de_cero = z.notna() & (z.abs() < umbral_salida)

    n = len(s)
    entradas_largo = pd.Series(False, index=s.index)
    salidas_largo = pd.Series(False, index=s.index)
    entradas_corto = pd.Series(False, index=s.index)
    salidas_corto = pd.Series(False, index=s.index)

    posicion = 0  # 0 = plana, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    idx = s.index
    for i in range(n):
        if posicion == 0:
            if bool(spread_barato.iloc[i]):
                posicion = 1
                barras_en_posicion = 0
                entradas_largo.iloc[i] = True
            elif bool(spread_caro.iloc[i]):
                posicion = -1
                barras_en_posicion = 0
                entradas_corto.iloc[i] = True
        else:
            barras_en_posicion += 1
            salir_por_reversion = bool(cerca_de_cero.iloc[i])
            salir_por_tiempo = barras_en_posicion >= n_max

            if posicion == 1 and (salir_por_reversion or salir_por_tiempo):
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
            elif posicion == -1 and (salir_por_reversion or salir_por_tiempo):
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto