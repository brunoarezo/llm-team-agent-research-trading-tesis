import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "ventana_disp": (2, 6, "int"),
    "disp_mult": (1.2, 3.0, "float"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, ventana_disp, disp_mult):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    spread = log_a - log_b
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()

    ventana_larga = ventana * ventana_disp
    desv_larga = spread.rolling(window=ventana_larga, min_periods=ventana_larga).std()

    z = (spread - media) / desv

    dispersion_normal = desv < (disp_mult * desv_larga)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["desv_larga"] = desv_larga
    out["z"] = z
    out["dispersion_normal"] = dispersion_normal
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, ventana_disp, disp_mult):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, ventana_disp, disp_mult)

    z = ind["z"]
    dispersion_normal = ind["dispersion_normal"]

    valido = z.notna() & dispersion_normal

    entradas_largo = valido & (z < -umbral_entrada)
    entradas_corto = valido & (z > umbral_entrada)

    salidas_largo = z.notna() & (z.abs() < umbral_salida)
    salidas_corto = salidas_largo.copy()

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto