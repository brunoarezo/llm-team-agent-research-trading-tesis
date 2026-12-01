import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana_z": (20, 200, "int"),
    "umbral_in": (1.0, 3.0, "float"),
    "umbral_out": (0.1, 1.0, "float"),
    "stop_z": (2.5, 5.0, "float"),
    "vol_max": (1.2, 4.0, "float"),
}


def _residual(df_a, df_b):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    r = (log_a - log_b).reindex(df_a.index).astype(float)
    return r


def indicators(df_a, df_b, ventana_z, umbral_in, umbral_out, stop_z, vol_max):
    r = _residual(df_a, df_b)

    media = r.rolling(ventana_z, min_periods=ventana_z).mean()
    desv = r.rolling(ventana_z, min_periods=ventana_z).std(ddof=0)
    desv_segura = desv.replace(0.0, np.nan)
    z = (r - media) / desv_segura

    # Volatilidad realizada del residuo (retorno barra a barra) en la ventana,
    # comparada con su mediana de largo plazo (usando solo datos pasados).
    ret_r = r.diff()
    vol_local = ret_r.rolling(ventana_z, min_periods=ventana_z).std(ddof=0)
    vol_mediana_larga = vol_local.expanding(min_periods=ventana_z).median()
    vol_ratio = vol_local / vol_mediana_larga.replace(0.0, np.nan)

    out = pd.DataFrame(
        {
            "residual": r,
            "media": media,
            "desviacion": desv,
            "z_score": z,
            "vol_local": vol_local,
            "vol_mediana_larga": vol_mediana_larga,
            "vol_ratio": vol_ratio,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, ventana_z, umbral_in, umbral_out, stop_z, vol_max):
    ind = indicators(df_a, df_b, ventana_z, umbral_in, umbral_out, stop_z, vol_max)
    z = ind["z_score"]
    vol_ratio = ind["vol_ratio"]

    n = len(df_a)
    idx = df_a.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    vol_vals = vol_ratio.to_numpy()

    valido = ~np.isnan(z_vals) & ~np.isnan(vol_vals)
    regimen_ok = valido & (vol_vals <= vol_max)

    # Condiciones de spread barato / caro (largo el spread = comprar A, vender B)
    cond_entrada_largo = regimen_ok & (z_vals < -umbral_in)
    cond_salida_largo_normal = valido & (z_vals > -umbral_out)
    cond_stop_largo = valido & (z_vals < -stop_z)

    # Condiciones simétricas para corto el spread (spread caro)
    cond_entrada_corto = regimen_ok & (z_vals > umbral_in)
    cond_salida_corto_normal = valido & (z_vals < umbral_out)
    cond_stop_corto = valido & (z_vals > stop_z)

    en_largo_arr = np.zeros(n, dtype=bool)
    en_corto_arr = np.zeros(n, dtype=bool)
    ent_largo_arr = np.zeros(n, dtype=bool)
    sal_largo_arr = np.zeros(n, dtype=bool)
    ent_corto_arr = np.zeros(n, dtype=bool)
    sal_corto_arr = np.zeros(n, dtype=bool)

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    for i in range(n):
        salida_l = False
        salida_c = False

        if en_largo:
            barras_en_pos += 1
            if cond_salida_largo_normal[i] or cond_stop_largo[i]:
                salida_l = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            if cond_salida_corto_normal[i] or cond_stop_corto[i]:
                salida_c = True
                en_corto = False
                barras_en_pos = 0

        entrada_l = False
        entrada_c = False

        if not en_largo and not en_corto:
            if cond_entrada_largo[i]:
                entrada_l = True
                en_largo = True
                barras_en_pos = 0
            elif cond_entrada_corto[i]:
                entrada_c = True
                en_corto = True
                barras_en_pos = 0

        ent_largo_arr[i] = entrada_l
        sal_largo_arr[i] = salida_l
        ent_corto_arr[i] = entrada_c
        sal_corto_arr[i] = salida_c

    entradas_largo = pd.Series(ent_largo_arr, index=idx)
    salidas_largo = pd.Series(sal_largo_arr, index=idx)
    entradas_corto = pd.Series(ent_corto_arr, index=idx)
    salidas_corto = pd.Series(sal_corto_arr, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto