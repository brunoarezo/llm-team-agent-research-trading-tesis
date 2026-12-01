import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "barras_max": (5, 60, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, barras_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a) - np.log(close_b)
    media = spread.rolling(ventana, min_periods=ventana).mean()
    desviacion = spread.rolling(ventana, min_periods=ventana).std()
    z = (spread - media) / desviacion

    min_periods_ref = ventana * 4
    desv_min_ref = desviacion.rolling(min_periods_ref, min_periods=min_periods_ref).min()

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desviacion"] = desviacion
    out["z"] = z
    out["desv_min_ref"] = desv_min_ref
    out["desv_valida"] = desviacion > desv_min_ref
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, barras_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, barras_max)

    z = ind["z"]
    desv_valida = ind["desv_valida"].fillna(False)

    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_valid = z.notna() & desv_valida

    cond_largo_bruta = z_valid & (z < -umbral_z)
    cond_corto_bruta = z_valid & (z > umbral_z)

    z_prev = z.shift(1)
    cruce_cero_desde_abajo = z_valid & z_prev.notna() & (z_prev < 0) & (z >= 0)
    cruce_cero_desde_arriba = z_valid & z_prev.notna() & (z_prev > 0) & (z <= 0)

    en_posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    z_vals = z.values
    z_valid_vals = z_valid.values
    cond_largo_vals = cond_largo_bruta.values
    cond_corto_vals = cond_corto_bruta.values
    cruce_abajo_vals = cruce_cero_desde_abajo.values
    cruce_arriba_vals = cruce_cero_desde_arriba.values

    ent_l = np.zeros(n, dtype=bool)
    sal_l = np.zeros(n, dtype=bool)
    ent_c = np.zeros(n, dtype=bool)
    sal_c = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_posicion == 0:
            if cond_largo_vals[i]:
                en_posicion = 1
                barras_en_pos = 0
                ent_l[i] = True
            elif cond_corto_vals[i]:
                en_posicion = -1
                barras_en_pos = 0
                ent_c[i] = True
        elif en_posicion == 1:
            barras_en_pos += 1
            salir_por_cruce = bool(cruce_arriba_vals[i])
            salir_por_tiempo = barras_en_pos >= barras_max
            if salir_por_cruce or salir_por_tiempo:
                sal_l[i] = True
                en_posicion = 0
                barras_en_pos = 0
        elif en_posicion == -1:
            barras_en_pos += 1
            salir_por_cruce = bool(cruce_abajo_vals[i])
            salir_por_tiempo = barras_en_pos >= barras_max
            if salir_por_cruce or salir_por_tiempo:
                sal_c[i] = True
                en_posicion = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(ent_l, index=idx)
    salidas_largo = pd.Series(sal_l, index=idx)
    entradas_corto = pd.Series(ent_c, index=idx)
    salidas_corto = pd.Series(sal_c, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto