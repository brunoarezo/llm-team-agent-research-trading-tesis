import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.0, "float"),
    "hold_max": (10, 200, "int"),
    "compresion_mult": (0.5, 1.5, "float"),
}


def indicators(df_a, df_b, ventana, z_in, z_out, hold_max, compresion_mult):
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a) - np.log(close_b)

    media = spread.rolling(ventana, min_periods=ventana).mean()
    desv = spread.rolling(ventana, min_periods=ventana).std()

    z = (spread - media) / desv

    ventana_larga = 4 * ventana
    mediana_desv_larga = desv.rolling(
        ventana_larga, min_periods=ventana_larga
    ).median()

    comprimido = desv < (mediana_desv_larga * compresion_mult)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["mediana_desv_larga"] = mediana_desv_larga
    out["comprimido"] = comprimido

    return out


def generate_signals(df_a, df_b, ventana, z_in, z_out, hold_max, compresion_mult):
    ind = indicators(df_a, df_b, ventana, z_in, z_out, hold_max, compresion_mult)

    z = ind["z"]
    comprimido = ind["comprimido"].fillna(False)

    valido = z.notna()

    barato = valido & (z <= -z_in) & comprimido
    caro = valido & (z >= z_in) & comprimido

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    z_stop = z_in + 2.0

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    z_vals = z.values
    barato_vals = barato.values
    caro_vals = caro.values
    valido_vals = valido.values

    for i in range(n):
        zi = z_vals[i]
        v = valido_vals[i]

        if en_largo:
            barras_en_pos += 1
            salir = False
            if v and abs(zi) <= z_out:
                salir = True
            elif v and zi <= -z_stop:
                salir = True
            elif barras_en_pos >= hold_max:
                salir = True
            elif not v:
                salir = True
            if salir:
                salidas_largo.iloc[i] = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            salir = False
            if v and abs(zi) <= z_out:
                salir = True
            elif v and zi >= z_stop:
                salir = True
            elif barras_en_pos >= hold_max:
                salir = True
            elif not v:
                salir = True
            if salir:
                salidas_corto.iloc[i] = True
                en_corto = False
                barras_en_pos = 0

        if not en_largo and not en_corto:
            if barato_vals[i]:
                entradas_largo.iloc[i] = True
                en_largo = True
                barras_en_pos = 0
            elif caro_vals[i]:
                entradas_corto.iloc[i] = True
                en_corto = True
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto