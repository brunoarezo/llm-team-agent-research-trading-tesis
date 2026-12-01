import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (10, 150, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.05, 0.5, "float"),
    "hold_max": (10, 150, "int"),
    "deriva_max": (0.1, 2.0, "float"),
}


def _preparar(df_a, df_b, ventana):
    idx = df_a.index.intersection(df_b.index).sort_values()
    close_a = df_a["close"].reindex(idx)
    close_b = df_b["close"].reindex(idx)

    r = np.log(close_a / close_b)
    media = r.rolling(ventana, min_periods=ventana).mean()
    sigma = r.rolling(ventana, min_periods=ventana).std()
    z = (r - media) / sigma

    ventana_larga = 3 * ventana
    media_larga = r.rolling(ventana_larga, min_periods=ventana_larga).mean()
    sigma_larga = r.rolling(ventana_larga, min_periods=ventana_larga).std()
    deriva = (media - media_larga).abs()

    out = pd.DataFrame(index=idx)
    out["r"] = r
    out["media"] = media
    out["sigma"] = sigma
    out["z"] = z
    out["media_larga"] = media_larga
    out["sigma_larga"] = sigma_larga
    out["deriva"] = deriva
    return out


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max, deriva_max):
    out = _preparar(df_a, df_b, ventana)
    out["estacionario"] = out["deriva"] < (deriva_max * out["sigma_larga"])
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max, deriva_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max, deriva_max)
    idx = ind.index

    z = ind["z"].to_numpy()
    sigma = ind["sigma"].to_numpy()
    estacionario = ind["estacionario"].to_numpy()

    entradas_largo = np.zeros(len(idx), dtype=bool)
    salidas_largo = np.zeros(len(idx), dtype=bool)
    entradas_corto = np.zeros(len(idx), dtype=bool)
    salidas_corto = np.zeros(len(idx), dtype=bool)

    posicion = 0
    barras_en_pos = 0

    for i in range(len(idx)):
        zi = z[i]
        si = sigma[i]

        valido = (
            not np.isnan(zi)
            and not np.isinf(zi)
            and not np.isnan(si)
            and si > 0
            and bool(estacionario[i])
        )

        if posicion == 0:
            if valido and zi < -umbral_z:
                entradas_largo[i] = True
                posicion = 1
                barras_en_pos = 0
            elif valido and zi > umbral_z:
                entradas_corto[i] = True
                posicion = -1
                barras_en_pos = 0
        else:
            barras_en_pos += 1
            z_valida_salida = (not np.isnan(zi)) and (not np.isinf(zi))
            cruce_cero = z_valida_salida and abs(zi) < umbral_salida
            tiempo_agotado = barras_en_pos >= hold_max

            if posicion == 1 and (cruce_cero or tiempo_agotado):
                salidas_largo[i] = True
                posicion = 0
                barras_en_pos = 0
            elif posicion == -1 and (cruce_cero or tiempo_agotado):
                salidas_corto[i] = True
                posicion = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto