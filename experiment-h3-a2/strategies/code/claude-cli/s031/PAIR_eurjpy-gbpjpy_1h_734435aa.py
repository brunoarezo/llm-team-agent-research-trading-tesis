import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_momentum": (5, 40, "int"),
    "m_vol": (10, 80, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "z_salida": (0.0, 1.0, "float"),
    "h_barras": (10, 120, "int"),
}


def _momentum_normalizado(df, n_momentum, m_vol):
    ret_1 = df["close"].pct_change()
    ret_acum = df["close"].pct_change(n_momentum)
    vol = ret_1.rolling(m_vol, min_periods=m_vol).std()
    mom_norm = ret_acum / vol
    return mom_norm


def indicators(df_a, df_b, n_momentum, m_vol, umbral_z, z_salida, h_barras):
    mom_a = _momentum_normalizado(df_a, n_momentum, m_vol)
    mom_b = _momentum_normalizado(df_b, n_momentum, m_vol)

    diff = mom_a - mom_b

    out = pd.DataFrame(index=df_a.index)
    out["mom_a"] = mom_a
    out["mom_b"] = mom_b
    out["diff_momento"] = diff
    out["umbral_entrada_largo"] = -umbral_z
    out["umbral_entrada_corto"] = umbral_z
    out["umbral_salida"] = z_salida
    return out


def generate_signals(df_a, df_b, n_momentum, m_vol, umbral_z, z_salida, h_barras):
    ind = indicators(df_a, df_b, n_momentum, m_vol, umbral_z, z_salida, h_barras)
    diff = ind["diff_momento"]

    valido = diff.notna()

    cond_largo = valido & (diff < -umbral_z)
    cond_corto = valido & (diff > umbral_z)
    cond_cierre_convergencia = valido & (diff.abs() <= z_salida)
    cond_cruce_signo = valido & (np.sign(diff) != np.sign(diff.shift(1))) & diff.shift(1).notna()

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    idx = df_a.index
    for i in range(n):
        fecha = idx[i]

        if posicion == 0:
            if cond_largo.iloc[i]:
                entradas_largo.loc[fecha] = True
                posicion = 1
                barras_en_posicion = 0
            elif cond_corto.iloc[i]:
                entradas_corto.loc[fecha] = True
                posicion = -1
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            salir_por_convergencia = cond_cierre_convergencia.iloc[i] or cond_cruce_signo.iloc[i]
            salir_por_tiempo = barras_en_posicion >= h_barras

            if posicion == 1 and (salir_por_convergencia or salir_por_tiempo):
                salidas_largo.loc[fecha] = True
                posicion = 0
                barras_en_posicion = 0
            elif posicion == -1 and (salir_por_convergencia or salir_por_tiempo):
                salidas_corto.loc[fecha] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto