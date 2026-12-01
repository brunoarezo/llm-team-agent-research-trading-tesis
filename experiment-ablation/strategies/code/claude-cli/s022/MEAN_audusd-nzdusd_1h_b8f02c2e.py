import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.0, 1.0, "float"),
    "max_barras": (10, 300, "int"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, max_barras):
    # Solo "ventana" afecta al cálculo de los indicadores continuos;
    # el resto de parámetros se declaran para conservar la misma firma
    # que generate_signals, tal como exige el contrato.
    idx = df_a.index.intersection(df_b.index).sort_values()
    close_a = df_a["close"].reindex(idx)
    close_b = df_b["close"].reindex(idx)

    spread = np.log(close_a) - np.log(close_b)
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desviacion = spread.rolling(window=ventana, min_periods=ventana).std()
    z = (spread - media) / desviacion

    out = pd.DataFrame(
        {
            "spread": spread,
            "media": media,
            "desviacion": desviacion,
            "z": z,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, max_barras):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, max_barras)
    idx = ind.index
    z = ind["z"].to_numpy()

    n = len(z)
    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    estado = 0  # 0 = plano, 1 = largo spread (compra A, vende B), -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z[i]
        if np.isnan(zi):
            continue

        if estado == 0:
            if zi < -umbral_entrada:
                entradas_largo[i] = True
                estado = 1
                barras_en_pos = 0
            elif zi > umbral_entrada:
                entradas_corto[i] = True
                estado = -1
                barras_en_pos = 0

        elif estado == 1:
            barras_en_pos += 1
            if zi >= -umbral_salida or barras_en_pos >= max_barras:
                salidas_largo[i] = True
                estado = 0
                barras_en_pos = 0

        elif estado == -1:
            barras_en_pos += 1
            if zi <= umbral_salida or barras_en_pos >= max_barras:
                salidas_corto[i] = True
                estado = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo, index=idx, name="entradas_largo")
    salidas_largo = pd.Series(salidas_largo, index=idx, name="salidas_largo")
    entradas_corto = pd.Series(entradas_corto, index=idx, name="entradas_corto")
    salidas_corto = pd.Series(salidas_corto, index=idx, name="salidas_corto")

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto