import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "hold_max": (5, 60, "int"),
    "percentil_vol": (0.80, 0.98, "float"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max, percentil_vol):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    r = (log_a - log_b).reindex(df_a.index)

    media = r.rolling(ventana, min_periods=ventana).mean()
    desv = r.rolling(ventana, min_periods=ventana).std(ddof=0)
    desv = desv.replace(0.0, np.nan)

    z = (r - media) / desv

    # volatilidad realizada del residuo: desviacion de las diferencias de r
    dr = r.diff()
    vol_residuo = dr.rolling(ventana, min_periods=ventana).std(ddof=0)

    # decil (percentil) superior de las ultimas 250 barras, sin mirar al futuro
    umbral_vol = vol_residuo.rolling(250, min_periods=ventana).quantile(percentil_vol)

    dislocacion = vol_residuo >= umbral_vol

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = r
    out["media"] = media
    out["desviacion"] = desv
    out["z"] = z
    out["vol_residuo"] = vol_residuo
    out["umbral_vol_decil"] = umbral_vol
    out["dislocacion"] = dislocacion.astype(float)

    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max, percentil_vol):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max, percentil_vol)

    z = ind["z"]
    dislocacion = ind["dislocacion"].astype(bool)

    n = len(df_a.index)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    z_vals = z.values
    dislocacion_vals = dislocacion.values
    valid = ~np.isnan(z_vals)

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    for i in range(n):
        if not valid[i]:
            continue

        zi = z_vals[i]
        disloc_i = bool(dislocacion_vals[i]) if not np.isnan(dislocacion_vals[i]) else True

        if en_largo:
            barras_en_pos += 1
            if abs(zi) < umbral_salida or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            if abs(zi) < umbral_salida or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                en_corto = False
                barras_en_pos = 0
        else:
            if not disloc_i:
                if zi < -umbral_entrada:
                    entradas_largo.iloc[i] = True
                    en_largo = True
                    barras_en_pos = 0
                elif zi > umbral_entrada:
                    entradas_corto.iloc[i] = True
                    en_corto = True
                    barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto