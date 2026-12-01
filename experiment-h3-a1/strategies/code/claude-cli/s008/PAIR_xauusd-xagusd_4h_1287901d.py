import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (15, 60, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.0, 1.0, "float"),
    "umbral_stop": (2.5, 5.0, "float"),
    "barras_max": (15, 80, "int"),
}


def _retorno_normalizado(df, ventana):
    ret_1b = df["close"].pct_change()
    ret_acum = df["close"].pct_change(periods=ventana)
    vol = ret_1b.rolling(window=ventana, min_periods=ventana).std()
    return ret_acum / vol


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop, barras_max):
    idx = df_a.index.intersection(df_b.index)
    df_a = df_a.loc[idx]
    df_b = df_b.loc[idx]

    norm_a = _retorno_normalizado(df_a, ventana)
    norm_b = _retorno_normalizado(df_b, ventana)

    spread = norm_a - norm_b

    out = pd.DataFrame(index=idx)
    out["norm_a"] = norm_a
    out["norm_b"] = norm_b
    out["spread"] = spread
    out["umbral_entrada_pos"] = umbral_entrada
    out["umbral_entrada_neg"] = -umbral_entrada
    out["umbral_stop_pos"] = umbral_stop
    out["umbral_stop_neg"] = -umbral_stop
    out["umbral_salida"] = umbral_salida
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop, barras_max):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop, barras_max)
    spread = ind["spread"]

    idx = spread.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    spread_prev = spread.shift(1)

    valido = spread.notna() & spread_prev.notna()

    # Entrada largo spread: cae por debajo de -umbral_entrada (dislocación barata)
    cond_entrada_largo = valido & (spread < -umbral_entrada)
    # Entrada corto spread: sube por encima de +umbral_entrada (dislocación cara)
    cond_entrada_corto = valido & (spread > umbral_entrada)

    # Estado de posición simulado barra a barra para determinar salidas por
    # cruce de cero, por invalidación (stop) o por tiempo máximo en la posición.
    posicion = 0  # 0 sin posición, 1 largo spread, -1 corto spread
    barras_en_pos = 0

    spread_vals = spread.values
    entrada_largo_arr = np.zeros(n, dtype=bool)
    salida_largo_arr = np.zeros(n, dtype=bool)
    entrada_corto_arr = np.zeros(n, dtype=bool)
    salida_corto_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        s = spread_vals[i]
        if np.isnan(s):
            continue

        if posicion == 1:
            barras_en_pos += 1
            salir = (s >= -umbral_salida) or (s < -umbral_stop) or (barras_en_pos >= barras_max)
            if salir:
                salida_largo_arr[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            salir = (s <= umbral_salida) or (s > umbral_stop) or (barras_en_pos >= barras_max)
            if salir:
                salida_corto_arr[i] = True
                posicion = 0
                barras_en_pos = 0

        if posicion == 0:
            if s < -umbral_entrada:
                entrada_largo_arr[i] = True
                posicion = 1
                barras_en_pos = 0
            elif s > umbral_entrada:
                entrada_corto_arr[i] = True
                posicion = -1
                barras_en_pos = 0

    entradas_largo = pd.Series(entrada_largo_arr, index=idx)
    salidas_largo = pd.Series(salida_largo_arr, index=idx)
    entradas_corto = pd.Series(entrada_corto_arr, index=idx)
    salidas_corto = pd.Series(salida_corto_arr, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto