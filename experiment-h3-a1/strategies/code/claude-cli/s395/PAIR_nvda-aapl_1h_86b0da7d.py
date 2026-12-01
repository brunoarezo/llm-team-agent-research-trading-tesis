import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (10, 40, "int"),
    "umbral_z": (1.5, 3.0, "float"),
    "z_salida": (0.0, 0.5, "float"),
    "hold_max": (4, 21, "int"),
    "ventana_larga": (60, 250, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, z_salida, hold_max, ventana_larga):
    close_a = df_a["close"]
    close_b = df_b["close"]

    r = np.log(close_a) - np.log(close_b)

    media = r.rolling(window=ventana, min_periods=ventana).mean()
    desv = r.rolling(window=ventana, min_periods=ventana).std()

    z = (r - media) / desv

    desv_mediana_larga = desv.rolling(
        window=ventana_larga, min_periods=ventana_larga
    ).median()

    dispersion_alta = desv > desv_mediana_larga

    out = pd.DataFrame(
        {
            "r": r,
            "media": media,
            "desv": desv,
            "z": z,
            "desv_mediana_larga": desv_mediana_larga,
            "dispersion_alta": dispersion_alta,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, z_salida, hold_max, ventana_larga):
    ind = indicators(df_a, df_b, ventana, umbral_z, z_salida, hold_max, ventana_larga)
    z = ind["z"]
    dispersion_alta = ind["dispersion_alta"].fillna(False)

    n = len(z)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    z_vals = z.values
    disp_vals = dispersion_alta.values
    valid = ~np.isnan(z_vals)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    ent_l = np.zeros(n, dtype=bool)
    sal_l = np.zeros(n, dtype=bool)
    ent_c = np.zeros(n, dtype=bool)
    sal_c = np.zeros(n, dtype=bool)

    for i in range(n):
        if not valid[i]:
            continue

        zi = z_vals[i]

        if posicion == 0:
            if zi < -umbral_z and disp_vals[i]:
                posicion = 1
                barras_en_pos = 0
                ent_l[i] = True
            elif zi > umbral_z and disp_vals[i]:
                posicion = -1
                barras_en_pos = 0
                ent_c[i] = True
        elif posicion == 1:
            barras_en_pos += 1
            if abs(zi) < z_salida or barras_en_pos >= hold_max:
                sal_l[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if abs(zi) < z_salida or barras_en_pos >= hold_max:
                sal_c[i] = True
                posicion = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(ent_l, index=df_a.index)
    salidas_largo = pd.Series(sal_l, index=df_a.index)
    entradas_corto = pd.Series(ent_c, index=df_a.index)
    salidas_corto = pd.Series(sal_c, index=df_a.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto