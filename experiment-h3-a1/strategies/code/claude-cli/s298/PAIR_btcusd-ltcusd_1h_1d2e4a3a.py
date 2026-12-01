import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.5, "float"),
    "piso_vol": (0.3, 1.5, "float"),
    "hold_max": (24, 300, "int"),
}


def _log_ratio(df_a, df_b):
    close_a = df_a["close"].astype(float)
    close_b = df_b["close"].astype(float)
    ret_a = np.log(close_a / close_a.shift(1))
    ret_b = np.log(close_b / close_b.shift(1))
    ret_a = ret_a.fillna(0.0)
    ret_b = ret_b.fillna(0.0)
    cum_a = ret_a.cumsum()
    cum_b = ret_b.cumsum()
    return cum_a - cum_b


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, piso_vol, hold_max):
    ventana = int(ventana)

    log_ratio = _log_ratio(df_a, df_b)

    media = log_ratio.rolling(window=ventana, min_periods=ventana).mean()
    desv = log_ratio.rolling(window=ventana, min_periods=ventana).std(ddof=0)

    z = (log_ratio - media) / desv.replace(0.0, np.nan)

    desv_mediana = desv.rolling(window=500, min_periods=ventana).median()
    vol_ok = desv >= (piso_vol * desv_mediana)

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["desv_mediana_500"] = desv_mediana
    out["vol_ok"] = vol_ok.fillna(False)

    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, piso_vol, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, piso_vol, hold_max)

    z = ind["z"]
    vol_ok = ind["vol_ok"]
    valid = z.notna() & vol_ok

    entradas_largo = valid & (z <= -umbral_entrada)
    entradas_corto = valid & (z >= umbral_entrada)

    n = len(z)
    idx = z.index

    salidas_largo = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    entradas_largo_out = pd.Series(False, index=idx)
    entradas_corto_out = pd.Series(False, index=idx)

    hold_max_i = int(hold_max)

    z_vals = z.values
    valid_vals = valid.values
    entra_l_vals = entradas_largo.values
    entra_c_vals = entradas_corto.values

    sal_l = np.zeros(n, dtype=bool)
    sal_c = np.zeros(n, dtype=bool)
    ent_l = np.zeros(n, dtype=bool)
    ent_c = np.zeros(n, dtype=bool)

    for i in range(n):
        zi = z_vals[i]
        vi = valid_vals[i]

        if en_largo:
            barras_en_pos += 1
            salir = False
            if vi and abs(zi) <= umbral_salida:
                salir = True
            elif barras_en_pos >= hold_max_i:
                salir = True
            if salir:
                sal_l[i] = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            salir = False
            if vi and abs(zi) <= umbral_salida:
                salir = True
            elif barras_en_pos >= hold_max_i:
                salir = True
            if salir:
                sal_c[i] = True
                en_corto = False
                barras_en_pos = 0

        if not en_largo and not en_corto:
            if entra_l_vals[i]:
                ent_l[i] = True
                en_largo = True
                barras_en_pos = 0
            elif entra_c_vals[i]:
                ent_c[i] = True
                en_corto = True
                barras_en_pos = 0

    entradas_largo_out = pd.Series(ent_l, index=idx)
    entradas_corto_out = pd.Series(ent_c, index=idx)
    salidas_largo = pd.Series(sal_l, index=idx)
    salidas_corto = pd.Series(sal_c, index=idx)

    return entradas_largo_out, salidas_largo, entradas_corto_out, salidas_corto