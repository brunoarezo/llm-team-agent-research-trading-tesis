import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana_z": (40, 160, "int"),
    "banda_entrada": (1.2, 3.0, "float"),
    "banda_salida": (0.1, 1.0, "float"),
    "hold_max": (20, 120, "int"),
}


def _log_sum_spread(df_a, df_b):
    s = np.log(df_a["close"]) + np.log(df_b["close"])
    return s


def indicators(df_a, df_b, ventana_z, banda_entrada, banda_salida, hold_max):
    idx = df_a.index.intersection(df_b.index)
    df_a = df_a.loc[idx]
    df_b = df_b.loc[idx]

    s = _log_sum_spread(df_a, df_b)
    media = s.rolling(ventana_z, min_periods=ventana_z).mean()
    desv = s.rolling(ventana_z, min_periods=ventana_z).std()
    z = (s - media) / desv

    ventana_ref = 4 * ventana_z
    mediana_desv = desv.rolling(ventana_ref, min_periods=ventana_z).median()
    umbral_desv = mediana_desv / 2.0
    filtro_estacionario = desv > umbral_desv

    out = pd.DataFrame(index=idx)
    out["s"] = s
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["mediana_desv"] = mediana_desv
    out["umbral_desv"] = umbral_desv
    out["filtro_estacionario"] = filtro_estacionario
    out["banda_entrada"] = banda_entrada
    out["banda_salida"] = banda_salida
    out["hold_max"] = hold_max
    return out


def generate_signals(df_a, df_b, ventana_z, banda_entrada, banda_salida, hold_max):
    ind = indicators(df_a, df_b, ventana_z, banda_entrada, banda_salida, hold_max)
    z = ind["z"]
    z_prev = z.shift(1)
    filtro = ind["filtro_estacionario"]

    idx = ind.index
    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    valid = z.notna() & z_prev.notna() & filtro.fillna(False)

    cruce_abajo = valid & (z <= -banda_entrada) & (z_prev > -banda_entrada)
    cruce_arriba = valid & (z >= banda_entrada) & (z_prev < banda_entrada)

    entradas_largo = cruce_abajo & ~cruce_arriba
    entradas_corto = cruce_arriba & ~cruce_abajo

    cruce_salida = z.notna() & (z.abs() <= banda_salida)

    posicion = 0
    barras_en_pos = 0
    salidas_largo_list = []
    salidas_corto_list = []

    z_vals = z.values
    entradas_largo_vals = entradas_largo.values
    entradas_corto_vals = entradas_corto.values
    cruce_salida_vals = cruce_salida.values

    n = len(idx)
    sal_largo = np.zeros(n, dtype=bool)
    sal_corto = np.zeros(n, dtype=bool)
    ent_largo = np.zeros(n, dtype=bool)
    ent_corto = np.zeros(n, dtype=bool)

    for i in range(n):
        salida_por_tiempo = False
        salida_por_zscore = False

        if posicion != 0:
            barras_en_pos += 1
            if cruce_salida_vals[i]:
                salida_por_zscore = True
            elif barras_en_pos >= hold_max:
                salida_por_tiempo = True

        if posicion == 1 and (salida_por_zscore or salida_por_tiempo):
            sal_largo[i] = True
            posicion = 0
            barras_en_pos = 0
        elif posicion == -1 and (salida_por_zscore or salida_por_tiempo):
            sal_corto[i] = True
            posicion = 0
            barras_en_pos = 0

        if posicion == 0:
            if entradas_largo_vals[i]:
                ent_largo[i] = True
                posicion = 1
                barras_en_pos = 0
            elif entradas_corto_vals[i]:
                ent_corto[i] = True
                posicion = -1
                barras_en_pos = 0

    entradas_largo = pd.Series(ent_largo, index=idx)
    salidas_largo = pd.Series(sal_largo, index=idx)
    entradas_corto = pd.Series(ent_corto, index=idx)
    salidas_corto = pd.Series(sal_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto