import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (60, 180, "int"),
    "z_in": (1.0, 2.5, "float"),
    "z_out": (0.1, 1.0, "float"),
    "z_stop": (2.5, 5.0, "float"),
    "hold_max": (20, 150, "int"),
}


def indicators(df_a, df_b, ventana, z_in, z_out, z_stop, hold_max):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    r = log_a + log_b
    media = r.rolling(ventana, min_periods=ventana).mean()
    sigma = r.rolling(ventana, min_periods=ventana).std()

    z = (r - media) / sigma.replace(0.0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["log_a"] = log_a
    out["log_b"] = log_b
    out["r"] = r
    out["media"] = media
    out["sigma"] = sigma
    out["z"] = z
    return out


def generate_signals(df_a, df_b, ventana, z_in, z_out, z_stop, hold_max):
    ind = indicators(df_a, df_b, ventana, z_in, z_out, z_stop, hold_max)
    z = ind["z"]
    n = len(z)

    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    z_vals = z.to_numpy()

    en_largo = False
    en_corto = False
    barras_en_posicion = 0

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            barras_en_posicion += 1 if (en_largo or en_corto) else 0
            continue

        if en_largo:
            barras_en_posicion += 1
            salir = (abs(zi) < z_out) or (barras_en_posicion >= hold_max) or (abs(zi) > z_stop)
            if salir:
                salidas_largo.iloc[i] = True
                en_largo = False
                barras_en_posicion = 0
            continue

        if en_corto:
            barras_en_posicion += 1
            salir = (abs(zi) < z_out) or (barras_en_posicion >= hold_max) or (abs(zi) > z_stop)
            if salir:
                salidas_corto.iloc[i] = True
                en_corto = False
                barras_en_posicion = 0
            continue

        if zi < -z_in:
            entradas_largo.iloc[i] = True
            en_largo = True
            barras_en_posicion = 0
        elif zi > z_in:
            entradas_corto.iloc[i] = True
            en_corto = True
            barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto