import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_retorno": (15, 45, "int"),
    "ventana_z": (30, 120, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 0.8, "float"),
    "max_barras": (15, 70, "int"),
}


def indicators(df_a, df_b, ventana_retorno, ventana_z, umbral_entrada, umbral_salida, max_barras):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    r_a = log_a - log_a.shift(ventana_retorno)
    r_b = log_b - log_b.shift(ventana_retorno)

    spread = r_a - r_b
    media = spread.rolling(ventana_z).mean()
    sd = spread.rolling(ventana_z).std()

    z = (spread - media) / sd

    out = pd.DataFrame(index=df_a.index)
    out["r_a"] = r_a
    out["r_b"] = r_b
    out["spread"] = spread
    out["media"] = media
    out["sd"] = sd
    out["z"] = z
    return out


def generate_signals(df_a, df_b, ventana_retorno, ventana_z, umbral_entrada, umbral_salida, max_barras):
    ind = indicators(df_a, df_b, ventana_retorno, ventana_z, umbral_entrada, umbral_salida, max_barras)
    z = ind["z"]

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    z_vals = z.values

    for i in range(n):
        zi = z_vals[i]

        if posicion == 0:
            if not np.isnan(zi):
                if zi <= -umbral_entrada:
                    entradas_largo.iloc[i] = True
                    posicion = 1
                    barras_en_pos = 0
                elif zi >= umbral_entrada:
                    entradas_corto.iloc[i] = True
                    posicion = -1
                    barras_en_pos = 0
        else:
            barras_en_pos += 1
            convergio = (not np.isnan(zi)) and (abs(zi) <= umbral_salida)
            expiro = barras_en_pos >= max_barras

            if posicion == 1 and (convergio or expiro):
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
            elif posicion == -1 and (convergio or expiro):
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto