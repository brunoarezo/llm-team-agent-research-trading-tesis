import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida_z": (0.1, 1.0, "float"),
    "vol_mult": (1.1, 2.5, "float"),
    "hold_max": (10, 120, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida_z, vol_mult, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]
    vol_a = df_a["volume"]
    vol_b = df_b["volume"]

    idx = close_a.index.intersection(close_b.index)
    close_a = close_a.reindex(idx)
    close_b = close_b.reindex(idx)
    vol_a = vol_a.reindex(idx)
    vol_b = vol_b.reindex(idx)

    spread = np.log(close_a) - np.log(close_b)

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()

    z = (spread - media) / desv.replace(0.0, np.nan)

    vol_a_media = vol_a.rolling(window=ventana, min_periods=ventana).mean()
    vol_b_media = vol_b.rolling(window=ventana, min_periods=ventana).mean()

    expansion_a = vol_a > (vol_mult * vol_a_media)
    expansion_b = vol_b > (vol_mult * vol_b_media)
    expansion_conjunta = expansion_a & expansion_b

    out = pd.DataFrame(index=idx)
    out["spread"] = spread
    out["media_spread"] = media
    out["desv_spread"] = desv
    out["z"] = z
    out["vol_a"] = vol_a
    out["vol_b"] = vol_b
    out["vol_a_media"] = vol_a_media
    out["vol_b_media"] = vol_b_media
    out["expansion_a"] = expansion_a
    out["expansion_b"] = expansion_b
    out["expansion_conjunta"] = expansion_conjunta

    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida_z, vol_mult, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_salida_z, vol_mult, hold_max)

    z = ind["z"]
    expansion_conjunta = ind["expansion_conjunta"]

    z_valido = z.notna()

    spread_barato = (z < -umbral_z) & expansion_conjunta & z_valido
    spread_caro = (z > umbral_z) & expansion_conjunta & z_valido

    # Aseguramos exclusividad mutua entre entradas largo/corto en la misma barra
    entradas_largo = spread_barato & ~spread_caro
    entradas_corto = spread_caro & ~spread_barato

    condicion_salida_z = z.abs() < umbral_salida_z

    n = len(z)
    en_largo = False
    en_corto = False
    barras_en_largo = 0
    barras_en_corto = 0

    salidas_largo = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    entradas_largo_final = pd.Series(False, index=z.index)
    entradas_corto_final = pd.Series(False, index=z.index)

    idx = z.index

    for i in range(n):
        fecha = idx[i]
        z_actual = z.iloc[i]

        if pd.isna(z_actual):
            if en_largo:
                barras_en_largo += 1
                if barras_en_largo >= hold_max:
                    salidas_largo.iloc[i] = True
                    en_largo = False
                    barras_en_largo = 0
            if en_corto:
                barras_en_corto += 1
                if barras_en_corto >= hold_max:
                    salidas_corto.iloc[i] = True
                    en_corto = False
                    barras_en_corto = 0
            continue

        if en_largo:
            barras_en_largo += 1
            salir = condicion_salida_z.iloc[i] or (barras_en_largo >= hold_max)
            if salir:
                salidas_largo.iloc[i] = True
                en_largo = False
                barras_en_largo = 0
        elif en_corto:
            barras_en_corto += 1
            salir = condicion_salida_z.iloc[i] or (barras_en_corto >= hold_max)
            if salir:
                salidas_corto.iloc[i] = True
                en_corto = False
                barras_en_corto = 0

        if not en_largo and not en_corto:
            if entradas_largo.iloc[i]:
                entradas_largo_final.iloc[i] = True
                en_largo = True
                barras_en_largo = 0
            elif entradas_corto.iloc[i]:
                entradas_corto_final.iloc[i] = True
                en_corto = True
                barras_en_corto = 0

    return entradas_largo_final, salidas_largo, entradas_corto_final, salidas_corto