import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_n": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.5, "float"),
    "disloc_n": (2, 12, "int"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, z_n, z_entrada, z_salida, disloc_n, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    s = np.log(close_a) - np.log(close_b)
    media = s.rolling(z_n, min_periods=z_n).mean()
    desv = s.rolling(z_n, min_periods=z_n).std()
    z = (s - media) / desv

    r_a = np.log(close_a).diff(disloc_n)
    r_b = np.log(close_b).diff(disloc_n)
    comun = (r_a + r_b).abs()
    relativo = (r_a - r_b).abs()
    atribucion_unica_pata = comun < relativo

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = s
    out["media_spread"] = media
    out["desv_spread"] = desv
    out["z"] = z
    out["r_eur"] = r_a
    out["r_gbp"] = r_b
    out["componente_comun"] = comun
    out["componente_relativa"] = relativo
    out["atribucion_unica_pata"] = atribucion_unica_pata
    return out


def generate_signals(df_a, df_b, z_n, z_entrada, z_salida, disloc_n, hold_max):
    ind = indicators(df_a, df_b, z_n, z_entrada, z_salida, disloc_n, hold_max)
    z = ind["z"]
    atribucion = ind["atribucion_unica_pata"].fillna(False)

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    z_valid = z.notna()

    señal_largo_bruta = z_valid & atribucion & (z <= -z_entrada)
    señal_corto_bruta = z_valid & atribucion & (z >= z_entrada)
    señal_salida_bruta = z_valid & (z.abs() <= z_salida)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    z_vals = z.values
    entrar_largo = señal_largo_bruta.values
    entrar_corto = señal_corto_bruta.values
    salir_reversion = señal_salida_bruta.values

    out_entradas_largo = np.zeros(n, dtype=bool)
    out_salidas_largo = np.zeros(n, dtype=bool)
    out_entradas_corto = np.zeros(n, dtype=bool)
    out_salidas_corto = np.zeros(n, dtype=bool)

    for i in range(n):
        if posicion == 0:
            if entrar_largo[i]:
                out_entradas_largo[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif entrar_corto[i]:
                out_entradas_corto[i] = True
                posicion = -1
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            debe_salir = salir_reversion[i] or (barras_en_posicion >= hold_max)
            if debe_salir:
                if posicion == 1:
                    out_salidas_largo[i] = True
                else:
                    out_salidas_corto[i] = True
                posicion = 0
                barras_en_posicion = 0

    entradas_largo = pd.Series(out_entradas_largo, index=df_a.index)
    salidas_largo = pd.Series(out_salidas_largo, index=df_a.index)
    entradas_corto = pd.Series(out_entradas_corto, index=df_a.index)
    salidas_corto = pd.Series(out_salidas_corto, index=df_a.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto