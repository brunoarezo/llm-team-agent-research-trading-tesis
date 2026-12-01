import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "min_barras": (2, 6, "int"),
    "hold_max": (3, 7, "int"),
    "umbral_salida": (0.3, 0.8, "float"),
}


def _session_return(df):
    dias = df.index.normalize()
    primer_close = df["close"].groupby(dias).transform("first")
    barra_num = df.groupby(dias).cumcount()
    ret = (df["close"] / primer_close) - 1.0
    return ret, barra_num, dias


def indicators(df_a, df_b, ventana, umbral_z, min_barras, hold_max, umbral_salida):
    idx = df_a.index.intersection(df_b.index)
    a = df_a.loc[idx].copy()
    b = df_b.loc[idx].copy()

    ret_a, barra_num, dias = _session_return(a)
    ret_b, _, _ = _session_return(b)

    d = ret_a - ret_b

    dias_series = pd.Series(dias.values, index=d.index)
    d_diario = d.groupby(dias_series).last()
    desv_diaria = d_diario.rolling(ventana, min_periods=ventana).std()
    desv_diaria_shift = desv_diaria.shift(1)
    desv = dias_series.map(desv_diaria_shift)
    desv.index = d.index

    z = d / desv

    out = pd.DataFrame(index=idx)
    out["ret_a_sesion"] = ret_a
    out["ret_b_sesion"] = ret_b
    out["d"] = d
    out["desv_d"] = desv
    out["z"] = z
    out["barra_num"] = barra_num.values
    out["dias"] = dias.values

    return out


def generate_signals(df_a, df_b, ventana, umbral_z, min_barras, hold_max, umbral_salida):
    ind = indicators(df_a, df_b, ventana, umbral_z, min_barras, hold_max, umbral_salida)

    idx = ind.index
    z = ind["z"]
    barra_num = ind["barra_num"]
    dias = pd.Series(ind["dias"].values, index=idx)

    barras_por_dia = dias.groupby(dias).transform("size")
    es_ultima_barra = (barra_num.values == (barras_por_dia.values - 1))
    sesion_materializada = barra_num.values >= min_barras

    z_valid = z.notna().values
    z_vals = z.fillna(0.0).values

    entradas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    cond_valida = sesion_materializada & z_valid

    entradas_largo_arr = cond_valida & (z_vals < -umbral_z)
    entradas_corto_arr = cond_valida & (z_vals > umbral_z)

    entradas_largo[:] = entradas_largo_arr
    entradas_corto[:] = entradas_corto_arr

    n = len(idx)
    sal_largo_arr = np.zeros(n, dtype=bool)
    sal_corto_arr = np.zeros(n, dtype=bool)

    posicion = 0  # 0 sin, 1 largo, -1 corto
    barras_en_pos = 0

    for i in range(n):
        if posicion == 1:
            barras_en_pos += 1
            salir = (
                es_ultima_barra[i]
                or (z_valid[i] and abs(z_vals[i]) < umbral_salida)
                or (barras_en_pos >= hold_max)
            )
            if salir:
                sal_largo_arr[i] = True
                posicion = 0
                barras_en_pos = 0
                continue
        elif posicion == -1:
            barras_en_pos += 1
            salir = (
                es_ultima_barra[i]
                or (z_valid[i] and abs(z_vals[i]) < umbral_salida)
                or (barras_en_pos >= hold_max)
            )
            if salir:
                sal_corto_arr[i] = True
                posicion = 0
                barras_en_pos = 0
                continue

        if posicion == 0:
            if entradas_largo_arr[i]:
                posicion = 1
                barras_en_pos = 0
            elif entradas_corto_arr[i]:
                posicion = -1
                barras_en_pos = 0
        else:
            entradas_largo_arr[i] = False
            entradas_corto_arr[i] = False

    entradas_largo = pd.Series(entradas_largo_arr, index=idx)
    entradas_corto = pd.Series(entradas_corto_arr, index=idx)
    salidas_largo = pd.Series(sal_largo_arr, index=idx)
    salidas_corto = pd.Series(sal_corto_arr, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto