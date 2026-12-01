import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "umbral_stop": (3.0, 6.0, "float"),
    "hold_max": (10, 200, "int"),
}


def _construir_base(df_a, df_b, ventana):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"].astype(float)
    close_b = df_b.loc[idx, "close"].astype(float)

    ratio = np.log(close_a) - np.log(close_b)
    media = ratio.rolling(window=ventana, min_periods=ventana).mean()
    sigma = ratio.rolling(window=ventana, min_periods=ventana).std(ddof=0)
    z = (ratio - media) / sigma.replace(0.0, np.nan)
    sigma_mediana = sigma.rolling(window=300, min_periods=50).median()
    vol_alta = sigma > sigma_mediana

    base = pd.DataFrame(index=idx)
    base["ratio"] = ratio
    base["media"] = media
    base["sigma"] = sigma
    base["z"] = z
    base["sigma_mediana"] = sigma_mediana
    base["vol_alta"] = vol_alta
    return base


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop, hold_max):
    base = _construir_base(df_a, df_b, ventana)
    return base


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop, hold_max):
    base = _construir_base(df_a, df_b, ventana)
    idx = base.index
    n = len(idx)

    z = base["z"].to_numpy()
    vol_alta = base["vol_alta"].to_numpy()

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    posicion = 0
    barras_en_posicion = 0

    for i in range(n):
        zi = z[i]
        vi = vol_alta[i]

        if not np.isnan(zi):
            valido = bool(vi) if not np.isnan(vi) else False

            if posicion == 1:
                barras_en_posicion += 1
                if abs(zi) < umbral_salida or abs(zi) > umbral_stop or barras_en_posicion >= hold_max:
                    salidas_largo[i] = True
                    posicion = 0
                    barras_en_posicion = 0
            elif posicion == -1:
                barras_en_posicion += 1
                if abs(zi) < umbral_salida or abs(zi) > umbral_stop or barras_en_posicion >= hold_max:
                    salidas_corto[i] = True
                    posicion = 0
                    barras_en_posicion = 0

            if posicion == 0 and valido:
                if zi < -umbral_entrada:
                    entradas_largo[i] = True
                    posicion = 1
                    barras_en_posicion = 0
                elif zi > umbral_entrada:
                    entradas_corto[i] = True
                    posicion = -1
                    barras_en_posicion = 0

    entradas_largo = pd.Series(entradas_largo, index=idx, name="entradas_largo")
    salidas_largo = pd.Series(salidas_largo, index=idx, name="salidas_largo")
    entradas_corto = pd.Series(entradas_corto, index=idx, name="entradas_corto")
    salidas_corto = pd.Series(salidas_corto, index=idx, name="salidas_corto")

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto