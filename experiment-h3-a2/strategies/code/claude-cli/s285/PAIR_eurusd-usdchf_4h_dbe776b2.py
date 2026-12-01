import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.5, "float"),
    "hold_max": (10, 120, "int"),
}


def _spread_zscore(df_a, df_b, ventana):
    close_a = df_a["close"]
    close_b = df_b["close"]

    idx = close_a.index.intersection(close_b.index)
    close_a = close_a.loc[idx]
    close_b = close_b.loc[idx]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    # s = log(eurusd) + log(usdchf): usdchf está invertido respecto al dólar,
    # por lo que la suma aísla el componente eur/chf implícito (anclado por el SNB).
    s = log_a + log_b

    media = s.rolling(window=ventana, min_periods=ventana).mean()
    desvio = s.rolling(window=ventana, min_periods=ventana).std(ddof=0)

    z = (s - media) / desvio.replace(0.0, np.nan)

    return idx, s, media, desvio, z


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max):
    idx, s, media, desvio, z = _spread_zscore(df_a, df_b, ventana)

    out = pd.DataFrame(index=idx)
    out["spread"] = s
    out["media"] = media
    out["desvio"] = desvio
    out["zscore"] = z
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max):
    idx, s, media, desvio, z = _spread_zscore(df_a, df_b, ventana)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    n = len(z_vals)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    entradas_largo_arr = np.zeros(n, dtype=bool)
    salidas_largo_arr = np.zeros(n, dtype=bool)
    entradas_corto_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            if posicion != 0:
                barras_en_pos += 1
                if barras_en_pos >= hold_max:
                    if posicion == 1:
                        salidas_largo_arr[i] = True
                    else:
                        salidas_corto_arr[i] = True
                    posicion = 0
                    barras_en_pos = 0
            continue

        if posicion == 0:
            # Spread barato (z muy negativo) -> largo spread: comprar A, vender B
            if zi < -umbral_entrada:
                entradas_largo_arr[i] = True
                posicion = 1
                barras_en_pos = 0
            # Spread caro (z muy positivo) -> corto spread: vender A, comprar B
            elif zi > umbral_entrada:
                entradas_corto_arr[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if zi > -umbral_salida or barras_en_pos >= hold_max:
                salidas_largo_arr[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if zi < umbral_salida or barras_en_pos >= hold_max:
                salidas_corto_arr[i] = True
                posicion = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo_arr, index=idx)
    salidas_largo = pd.Series(salidas_largo_arr, index=idx)
    entradas_corto = pd.Series(entradas_corto_arr, index=idx)
    salidas_corto = pd.Series(salidas_corto_arr, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto