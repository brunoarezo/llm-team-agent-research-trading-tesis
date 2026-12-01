import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (100, 400, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "z_stop": (3.0, 6.0, "float"),
    "max_hold": (20, 200, "int"),
}


def _z_score(df_a, df_b, ventana):
    idx = df_a.index.intersection(df_b.index)
    idx = idx.sort_values()
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    ratio = close_a / close_b
    media = ratio.rolling(window=ventana, min_periods=ventana).mean()
    desviacion = ratio.rolling(window=ventana, min_periods=ventana).std()
    z = (ratio - media) / desviacion
    z = z.replace([np.inf, -np.inf], np.nan)

    return idx, ratio, media, desviacion, z


def indicators(df_a, df_b, ventana, z_entrada, z_salida, z_stop, max_hold):
    idx, ratio, media, desviacion, z = _z_score(df_a, df_b, ventana)

    out = pd.DataFrame(
        {
            "ratio": ratio,
            "media_ratio": media,
            "desviacion_ratio": desviacion,
            "z": z,
        },
        index=idx,
    )
    return out.reindex(df_a.index)


def generate_signals(df_a, df_b, ventana, z_entrada, z_salida, z_stop, max_hold):
    idx, ratio, media, desviacion, z = _z_score(df_a, df_b, ventana)
    z_vals = z.values
    n = len(z_vals)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    posicion = 0  # 0: plano, 1: largo el spread, -1: corto el spread
    barras_en_posicion = 0

    for i in range(n):
        zi = z_vals[i]
        if np.isnan(zi):
            continue

        if posicion == 0:
            if zi < -z_entrada:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif zi > z_entrada:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1

            if posicion == 1:
                salir = (
                    abs(zi) < z_salida
                    or zi < -z_stop
                    or barras_en_posicion >= max_hold
                )
                if salir:
                    salidas_largo.iloc[i] = True
                    posicion = 0
                    barras_en_posicion = 0
            else:  # posicion == -1
                salir = (
                    abs(zi) < z_salida
                    or zi > z_stop
                    or barras_en_posicion >= max_hold
                )
                if salir:
                    salidas_corto.iloc[i] = True
                    posicion = 0
                    barras_en_posicion = 0

    entradas_largo = entradas_largo.reindex(df_a.index, fill_value=False)
    salidas_largo = salidas_largo.reindex(df_a.index, fill_value=False)
    entradas_corto = entradas_corto.reindex(df_a.index, fill_value=False)
    salidas_corto = salidas_corto.reindex(df_a.index, fill_value=False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto