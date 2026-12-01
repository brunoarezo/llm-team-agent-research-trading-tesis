import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "hold_max": (10, 120, "int"),
}


def _spread_zscore(df_a, df_b, ventana):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = (log_a - log_b).reindex(df_a.index.union(df_b.index)).sort_index()
    spread = spread.loc[df_a.index.intersection(df_b.index)]
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()
    z = (spread - media) / desv
    return spread, media, desv, z


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max):
    idx = df_a.index.intersection(df_b.index)
    spread, media, desv, z = _spread_zscore(df_a, df_b, ventana)

    out = pd.DataFrame(index=idx)
    out["log_close_a"] = np.log(df_a.loc[idx, "close"])
    out["log_close_b"] = np.log(df_b.loc[idx, "close"])
    out["spread"] = spread.loc[idx]
    out["media_spread"] = media.loc[idx]
    out["desv_spread"] = desv.loc[idx]
    out["zscore"] = z.loc[idx]
    out["umbral_entrada"] = umbral_entrada
    out["umbral_salida"] = umbral_salida
    out["hold_max"] = hold_max
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max):
    idx = df_a.index.intersection(df_b.index)
    _, _, _, z = _spread_zscore(df_a, df_b, ventana)
    z = z.loc[idx]

    n = len(z)
    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_prev = z.shift(1)

    cruce_bajo_entrada = (z < -umbral_entrada) & (z_prev >= -umbral_entrada)
    cruce_alto_entrada = (z > umbral_entrada) & (z_prev <= umbral_entrada)

    # Estado de posición simulado barra a barra para poder aplicar
    # la salida por reversión o por tiempo máximo en la misma pasada,
    # sin usar información futura (todo depende de z_t y del historial
    # de posición ya conocido hasta la barra actual).
    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    z_vals = z.values
    z_valid = ~np.isnan(z_vals)
    cruce_bajo_vals = cruce_bajo_entrada.values
    cruce_alto_vals = cruce_alto_entrada.values

    entradas_largo_arr = np.zeros(n, dtype=bool)
    salidas_largo_arr = np.zeros(n, dtype=bool)
    entradas_corto_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not z_valid[i]:
            continue

        zt = z_vals[i]

        if posicion == 1:
            barras_en_posicion += 1
            if abs(zt) < umbral_salida or barras_en_posicion >= hold_max:
                salidas_largo_arr[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            if abs(zt) < umbral_salida or barras_en_posicion >= hold_max:
                salidas_corto_arr[i] = True
                posicion = 0
                barras_en_posicion = 0

        if posicion == 0:
            if cruce_bajo_vals[i]:
                entradas_largo_arr[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif cruce_alto_vals[i]:
                entradas_corto_arr[i] = True
                posicion = -1
                barras_en_posicion = 0

    entradas_largo = pd.Series(entradas_largo_arr, index=idx)
    salidas_largo = pd.Series(salidas_largo_arr, index=idx)
    entradas_corto = pd.Series(entradas_corto_arr, index=idx)
    salidas_corto = pd.Series(salidas_corto_arr, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto