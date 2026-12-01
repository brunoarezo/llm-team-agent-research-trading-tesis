import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.0, "float"),
    "max_hold": (10, 200, "int"),
    "pctl_vol": (70, 95, "int"),
}


def indicators(df_a, df_b, ventana, z_in, z_out, max_hold, pctl_vol):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    r = np.log(close_a) - np.log(close_b)
    media = r.rolling(ventana, min_periods=ventana).mean()
    desv = r.rolling(ventana, min_periods=ventana).std()

    media_prev = media.shift(1)
    desv_prev = desv.shift(1)
    r_prev = r.shift(1)

    z = (r_prev - media_prev) / desv_prev.replace(0, np.nan)

    vol_thresh = desv_prev.rolling(500, min_periods=ventana).quantile(pctl_vol / 100.0)
    vol_thresh_prev = vol_thresh.shift(1)

    out = pd.DataFrame(index=idx)
    out["r"] = r
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["desv_prev"] = desv_prev
    out["vol_thresh_prev"] = vol_thresh_prev
    out["regimen_ok"] = desv_prev <= vol_thresh_prev

    return out


def generate_signals(df_a, df_b, ventana, z_in, z_out, max_hold, pctl_vol):
    ind = indicators(df_a, df_b, ventana, z_in, z_out, max_hold, pctl_vol)
    idx = ind.index
    n = len(idx)

    z = ind["z"]
    regimen_ok = ind["regimen_ok"].fillna(False)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    ok_vals = regimen_ok.to_numpy()

    en_largo = False
    en_corto = False
    barras_desde_entrada = 0

    entradas_largo_arr = np.zeros(n, dtype=bool)
    salidas_largo_arr = np.zeros(n, dtype=bool)
    entradas_corto_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        zi = z_vals[i]
        oki = ok_vals[i]
        valido = not np.isnan(zi) and oki

        if en_largo:
            barras_desde_entrada += 1
            if (valido and abs(zi) < z_out) or barras_desde_entrada >= max_hold:
                salidas_largo_arr[i] = True
                en_largo = False
        elif en_corto:
            barras_desde_entrada += 1
            if (valido and abs(zi) < z_out) or barras_desde_entrada >= max_hold:
                salidas_corto_arr[i] = True
                en_corto = False

        if not en_largo and not en_corto and valido:
            if zi < -z_in:
                entradas_largo_arr[i] = True
                en_largo = True
                barras_desde_entrada = 0
            elif zi > z_in:
                entradas_corto_arr[i] = True
                en_corto = True
                barras_desde_entrada = 0

    entradas_largo = pd.Series(entradas_largo_arr, index=idx)
    salidas_largo = pd.Series(salidas_largo_arr, index=idx)
    entradas_corto = pd.Series(entradas_corto_arr, index=idx)
    salidas_corto = pd.Series(salidas_corto_arr, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto