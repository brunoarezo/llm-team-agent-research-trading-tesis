import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 0.6, "float"),
    "max_barras": (5, 60, "int"),
    "filtro_rango": (1.2, 4.0, "float"),
}


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida, max_barras, filtro_rango):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    spread = log_a - log_b
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()

    zscore = (spread - media) / desv.replace(0.0, np.nan)

    rango_barra = df_a["high"] - df_a["low"]
    rango_medio = rango_barra.rolling(window=ventana, min_periods=ventana).mean()
    rango_relativo = rango_barra / rango_medio.replace(0.0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media_spread"] = media
    out["desv_spread"] = desv
    out["zscore"] = zscore
    out["rango_relativo"] = rango_relativo

    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida, max_barras, filtro_rango):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_salida, max_barras, filtro_rango)
    z = ind["zscore"]
    rango_ok = ind["rango_relativo"] <= filtro_rango

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    z_vals = z.to_numpy()
    rango_ok_vals = rango_ok.to_numpy()

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        valido = not np.isnan(zi)

        if en_largo:
            barras_en_pos += 1
            salir = valido and zi >= -umbral_salida
            salir = salir or barras_en_pos >= max_barras
            if salir:
                salidas_largo.iloc[i] = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            salir = valido and zi <= umbral_salida
            salir = salir or barras_en_pos >= max_barras
            if salir:
                salidas_corto.iloc[i] = True
                en_corto = False
                barras_en_pos = 0

        if not en_largo and not en_corto and valido and rango_ok_vals[i]:
            if zi <= -umbral_z:
                entradas_largo.iloc[i] = True
                en_largo = True
                barras_en_pos = 0
            elif zi >= umbral_z:
                entradas_corto.iloc[i] = True
                en_corto = True
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto