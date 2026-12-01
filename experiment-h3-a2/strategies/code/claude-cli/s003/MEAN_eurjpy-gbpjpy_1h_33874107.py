import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (60, 250, "int"),
    "ventana_regimen": (250, 750, "int"),
    "umbral_z": (1.2, 3.0, "float"),
    "umbral_salida": (0.1, 0.8, "float"),
    "barras_max": (24, 96, "int"),
}


def _sesion_valida(index):
    horas = index.hour
    return (horas >= 6) & (horas < 22)


def indicators(df_a, df_b, ventana, ventana_regimen, umbral_z, umbral_salida, barras_max):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    s = np.log(close_a) - np.log(close_b)

    media = s.rolling(window=ventana, min_periods=ventana).mean()
    sigma = s.rolling(window=ventana, min_periods=ventana).std()
    z = (s - media) / sigma

    mediana_sigma_larga = sigma.rolling(window=ventana_regimen, min_periods=ventana_regimen).median()
    regimen_ok = sigma <= (2.5 * mediana_sigma_larga)

    sesion_ok = pd.Series(_sesion_valida(idx), index=idx)

    umbral_stop = 3.5 * (umbral_z / 2.0)

    out = pd.DataFrame(index=idx)
    out["spread"] = s
    out["media"] = media
    out["sigma"] = sigma
    out["z"] = z
    out["mediana_sigma_larga"] = mediana_sigma_larga
    out["regimen_ok"] = regimen_ok
    out["sesion_ok"] = sesion_ok
    out["umbral_stop"] = umbral_stop
    return out


def generate_signals(df_a, df_b, ventana, ventana_regimen, umbral_z, umbral_salida, barras_max):
    ind = indicators(df_a, df_b, ventana, ventana_regimen, umbral_z, umbral_salida, barras_max)
    idx = ind.index

    z = ind["z"]
    valido = ind["regimen_ok"] & ind["sesion_ok"] & z.notna()

    umbral_stop = 3.5 * (umbral_z / 2.0)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    en_largo = False
    en_corto = False
    barras_en_largo = 0
    barras_en_corto = 0

    z_vals = z.values
    valido_vals = valido.values

    for i in range(len(idx)):
        zi = z_vals[i]
        vi = valido_vals[i]

        if en_largo:
            barras_en_largo += 1
            salir = False
            if not math.isnan(zi):
                if -umbral_salida <= zi <= umbral_salida:
                    salir = True
                elif abs(zi) >= umbral_stop:
                    salir = True
            if barras_en_largo >= barras_max:
                salir = True
            if salir:
                salidas_largo.iloc[i] = True
                en_largo = False
                barras_en_largo = 0

        elif en_corto:
            barras_en_corto += 1
            salir = False
            if not math.isnan(zi):
                if -umbral_salida <= zi <= umbral_salida:
                    salir = True
                elif abs(zi) >= umbral_stop:
                    salir = True
            if barras_en_corto >= barras_max:
                salir = True
            if salir:
                salidas_corto.iloc[i] = True
                en_corto = False
                barras_en_corto = 0

        else:
            if vi and not math.isnan(zi):
                if zi < -umbral_z:
                    entradas_largo.iloc[i] = True
                    en_largo = True
                    barras_en_largo = 0
                elif zi > umbral_z:
                    entradas_corto.iloc[i] = True
                    en_corto = True
                    barras_en_corto = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto