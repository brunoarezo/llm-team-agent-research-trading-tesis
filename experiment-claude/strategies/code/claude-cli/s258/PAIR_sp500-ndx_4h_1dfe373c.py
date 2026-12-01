import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_n": (20, 200, "int"),
    "disp_n": (10, 80, "int"),
    "disp_mediana_n": (100, 400, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "hold_max": (10, 80, "int"),
}


def indicators(df_a, df_b, z_n, disp_n, disp_mediana_n, umbral_z, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    spread = log_a - log_b

    media = spread.rolling(z_n).mean()
    desviacion = spread.rolling(z_n).std()
    z_score = (spread - media) / desviacion.replace(0, np.nan)

    delta_spread = spread.diff()
    dispersion = delta_spread.rolling(disp_n).std()
    dispersion_mediana = dispersion.rolling(disp_mediana_n).median()

    regimen_contenido = dispersion < dispersion_mediana

    out = pd.DataFrame(index=df_a.index)
    out["log_a"] = log_a
    out["log_b"] = log_b
    out["spread"] = spread
    out["media"] = media
    out["desviacion"] = desviacion
    out["z_score"] = z_score
    out["dispersion"] = dispersion
    out["dispersion_mediana"] = dispersion_mediana
    out["regimen_contenido"] = regimen_contenido
    return out


def generate_signals(df_a, df_b, z_n, disp_n, disp_mediana_n, umbral_z, hold_max):
    ind = indicators(df_a, df_b, z_n, disp_n, disp_mediana_n, umbral_z, hold_max)

    z = ind["z_score"]
    regimen_contenido = ind["regimen_contenido"]

    z_valido = z.notna()
    barato = z_valido & (z < -umbral_z) & regimen_contenido
    caro = z_valido & (z > umbral_z) & regimen_contenido

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    z_arr = z.values
    regimen_roto_arr = (~regimen_contenido).values
    barato_arr = barato.values
    caro_arr = caro.values
    z_valido_arr = z_valido.values

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    for i in range(n):
        if not en_largo and not en_corto:
            if barato_arr[i]:
                entradas_largo.iat[i] = True
                en_largo = True
                barras_en_pos = 0
                continue
            if caro_arr[i]:
                entradas_corto.iat[i] = True
                en_corto = True
                barras_en_pos = 0
                continue
        elif en_largo:
            barras_en_pos += 1
            cruzo_cero = z_valido_arr[i] and z_arr[i] >= 0
            regimen_roto = regimen_roto_arr[i]
            tiempo_agotado = barras_en_pos >= hold_max
            if cruzo_cero or regimen_roto or tiempo_agotado:
                salidas_largo.iat[i] = True
                en_largo = False
        elif en_corto:
            barras_en_pos += 1
            cruzo_cero = z_valido_arr[i] and z_arr[i] <= 0
            regimen_roto = regimen_roto_arr[i]
            tiempo_agotado = barras_en_pos >= hold_max
            if cruzo_cero or regimen_roto or tiempo_agotado:
                salidas_corto.iat[i] = True
                en_corto = False

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto