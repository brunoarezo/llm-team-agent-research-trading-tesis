import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana_retorno": (5, 60, "int"),
    "ventana_z": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "barras_max": (5, 60, "int"),
}


def _residuo(df_a, df_b, ventana_retorno):
    ret_a = df_a["close"].pct_change(ventana_retorno)
    ret_b = df_b["close"].pct_change(ventana_retorno)
    # eurgbp invertido: su retorno con signo cambiado aproxima el retorno de gbpeur
    return ret_a - (-ret_b)


def indicators(df_a, df_b, ventana_retorno, ventana_z, umbral_z, barras_max):
    residuo = _residuo(df_a, df_b, ventana_retorno)
    media = residuo.rolling(ventana_z).mean()
    desv = residuo.rolling(ventana_z).std(ddof=0)
    zscore = (residuo - media) / desv.replace(0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["ret_a"] = df_a["close"].pct_change(ventana_retorno)
    out["ret_b_inv"] = -df_b["close"].pct_change(ventana_retorno)
    out["residuo"] = residuo
    out["media"] = media
    out["desv"] = desv
    out["zscore"] = zscore
    return out


def generate_signals(df_a, df_b, ventana_retorno, ventana_z, umbral_z, barras_max):
    ind = indicators(df_a, df_b, ventana_retorno, ventana_z, umbral_z, barras_max)
    zscore = ind["zscore"]

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    z_prev = zscore.shift(1)

    cond_entrada_largo = (zscore < -umbral_z) & zscore.notna()
    cond_entrada_corto = (zscore > umbral_z) & zscore.notna()

    # cruce de cero: cambio de signo respecto a la barra anterior (usando datos ya cerrados)
    cruce_cero = (
        zscore.notna() & z_prev.notna() &
        (np.sign(zscore) != np.sign(z_prev))
    )

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    z_vals = zscore.values
    cruce_vals = cruce_cero.values

    for i in range(n):
        z = z_vals[i]

        if posicion == 0:
            if not np.isnan(z):
                if z < -umbral_z:
                    entradas_largo.iat[i] = True
                    posicion = 1
                    barras_en_pos = 0
                elif z > umbral_z:
                    entradas_corto.iat[i] = True
                    posicion = -1
                    barras_en_pos = 0
        else:
            barras_en_pos += 1
            salir_por_cruce = bool(cruce_vals[i])
            salir_por_tiempo = barras_en_pos >= barras_max

            if salir_por_cruce or salir_por_tiempo:
                if posicion == 1:
                    salidas_largo.iat[i] = True
                else:
                    salidas_corto.iat[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto