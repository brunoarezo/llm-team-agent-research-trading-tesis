import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana_z": (10, 120, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.5, "float"),
    "max_barras": (5, 60, "int"),
}


def _spread_zscore(df_a, df_b, ventana_z):
    idx = df_a.index.intersection(df_b.index)
    idx = idx.sort_values()

    close_a = df_a.loc[idx, "close"].astype(float)
    close_b = df_b.loc[idx, "close"].astype(float)

    spread = np.log(close_a) - np.log(close_b)

    media = spread.rolling(window=ventana_z, min_periods=ventana_z).mean()
    desviacion = spread.rolling(window=ventana_z, min_periods=ventana_z).std(ddof=0)

    zscore = (spread - media) / desviacion.replace(0.0, np.nan)

    out = pd.DataFrame(
        {
            "spread": spread,
            "media": media,
            "desviacion": desviacion,
            "zscore": zscore,
        },
        index=idx,
    )
    return out


def indicators(df_a, df_b, ventana_z, umbral_z=None, umbral_entrada=None, umbral_salida=None, max_barras=None):
    # ventana_z es el único parámetro que afecta el cálculo del indicador continuo;
    # el resto de parámetros del contrato solo afectan la lógica de señales.
    return _spread_zscore(df_a, df_b, ventana_z)


def generate_signals(df_a, df_b, ventana_z, umbral_entrada, umbral_salida, max_barras):
    ind = _spread_zscore(df_a, df_b, ventana_z)
    idx = ind.index
    z = ind["zscore"].to_numpy()
    n = len(z)

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    posicion = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    barras_en_posicion = 0

    for t in range(n):
        zt = z[t]
        if np.isnan(zt):
            continue

        if posicion == 0:
            if zt < -umbral_entrada:
                entradas_largo[t] = True
                posicion = 1
                barras_en_posicion = 0
            elif zt > umbral_entrada:
                entradas_corto[t] = True
                posicion = -1
                barras_en_posicion = 0

        elif posicion == 1:
            barras_en_posicion += 1
            if abs(zt) < umbral_salida or barras_en_posicion >= max_barras:
                salidas_largo[t] = True
                posicion = 0
                barras_en_posicion = 0

        elif posicion == -1:
            barras_en_posicion += 1
            if abs(zt) < umbral_salida or barras_en_posicion >= max_barras:
                salidas_corto[t] = True
                posicion = 0
                barras_en_posicion = 0

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto