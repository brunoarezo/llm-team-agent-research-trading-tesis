import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "k_vol": (1.2, 4.0, "float"),
    "max_barras": (10, 200, "int"),
}


def _compute(df_a, df_b, ventana, z_entrada, z_salida, k_vol, max_barras):
    s = np.log(df_a["close"]) - np.log(df_b["close"])

    media = s.rolling(ventana).mean()
    desv = s.rolling(ventana).std()

    # Todo desplazado una barra: el z de la barra t solo usa información
    # cerrada hasta t-1.
    s_prev = s.shift(1)
    media_prev = media.shift(1)
    desv_prev = desv.shift(1)

    z = (s_prev - media_prev) / desv_prev

    # Filtro de régimen: desv actual (ya desplazada, conocida en t) frente a
    # su mediana sobre las últimas 4*ventana observaciones de desv_prev.
    mediana_desv = desv_prev.rolling(4 * ventana).median()
    regimen_ok = desv_prev <= (k_vol * mediana_desv)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = s
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["mediana_desv"] = mediana_desv
    out["regimen_ok"] = regimen_ok
    return out


def indicators(df_a, df_b, ventana, z_entrada, z_salida, k_vol, max_barras):
    return _compute(df_a, df_b, ventana, z_entrada, z_salida, k_vol, max_barras)


def generate_signals(df_a, df_b, ventana, z_entrada, z_salida, k_vol, max_barras):
    ind = _compute(df_a, df_b, ventana, z_entrada, z_salida, k_vol, max_barras)
    z = ind["z"]
    regimen_ok = ind["regimen_ok"].fillna(False)

    z_prev1 = z.shift(1)  # z[t-1]
    z_prev2 = z.shift(2)  # z[t-2]

    valido = z.notna() & z_prev1.notna() & z_prev2.notna() & regimen_ok

    cruce_bajo_neg = (z_prev2.abs() < z_entrada) & (z_prev1 <= -z_entrada)
    cruce_sobre_pos = (z_prev2.abs() < z_entrada) & (z_prev1 >= z_entrada)

    entradas_largo = valido & cruce_bajo_neg
    entradas_corto = valido & cruce_sobre_pos

    salidas_largo = z_prev1 > -z_salida
    salidas_corto = z_prev1 < z_salida

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    # Garantizar exclusividad estricta entre las cuatro señales.
    entradas_corto = entradas_corto & ~entradas_largo
    salidas_largo = salidas_largo & ~entradas_largo & ~entradas_corto
    salidas_corto = salidas_corto & ~entradas_largo & ~entradas_corto

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto