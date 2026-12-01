import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.2, 1.0, "float"),
    "k_div": (2, 30, "int"),
    "umbral_d": (0.001, 0.02, "float"),
}


def _spread_and_div(df_a, df_b, k_div):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    s = log_a + log_b

    ret_a = log_a - log_a.shift(k_div)
    ret_b_inv = -(log_b - log_b.shift(k_div))
    d = ret_a - ret_b_inv

    return s, d


def indicators(df_a, df_b, ventana, z_in, z_out, k_div, umbral_d):
    s, d = _spread_and_div(df_a, df_b, k_div)

    media = s.rolling(ventana, min_periods=ventana).mean()
    desv = s.rolling(ventana, min_periods=ventana).std(ddof=0)
    z = (s - media) / desv.replace(0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = s
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["div"] = d
    out["abs_div"] = d.abs()
    return out


def generate_signals(df_a, df_b, ventana, z_in, z_out, k_div, umbral_d):
    ind = indicators(df_a, df_b, ventana, z_in, z_out, k_div, umbral_d)
    z = ind["z"]
    abs_div = ind["abs_div"]

    valid = z.notna() & abs_div.notna()

    dislocacion_asimetrica = valid & (abs_div > umbral_d)

    entradas_largo = dislocacion_asimetrica & (z < -z_in)
    entradas_corto = dislocacion_asimetrica & (z > z_in)

    # exclusividad por construcción: z no puede ser simultáneamente < -z_in y > z_in
    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)

    salida_por_z = z.abs() < z_out
    salidas_largo = salida_por_z.fillna(False)
    salidas_corto = salida_por_z.fillna(False)

    entradas_largo = entradas_largo & ~entradas_corto
    entradas_corto = entradas_corto & ~entradas_largo

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto