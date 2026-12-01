import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana_mediana": (60, 400, "int"),
    "ventana_rango": (10, 40, "int"),
    "umbral_entrada": (1.0, 4.0, "float"),
    "umbral_salida": (0.2, 1.5, "float"),
    "hold_max": (10, 90, "int"),
}


def indicators(df_a, df_b, ventana_mediana, ventana_rango, umbral_entrada, umbral_salida, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    s = (log_a - log_b).reindex(df_a.index)

    min_periodos_mediana = max(2, ventana_mediana // 4)
    mediana_s = s.rolling(ventana_mediana, min_periods=min_periodos_mediana).median()

    d = s - mediana_s

    cambio_s = s.diff().abs()
    min_periodos_rango = max(2, ventana_rango // 4)
    n = cambio_s.rolling(ventana_rango, min_periods=min_periodos_rango).mean()

    n_seguro = n.replace(0.0, np.nan)
    z = d / n_seguro

    out = pd.DataFrame(index=df_a.index)
    out["s"] = s
    out["mediana_s"] = mediana_s
    out["d"] = d
    out["n"] = n
    out["z"] = z
    return out


def generate_signals(df_a, df_b, ventana_mediana, ventana_rango, umbral_entrada, umbral_salida, hold_max):
    ind = indicators(df_a, df_b, ventana_mediana, ventana_rango, umbral_entrada, umbral_salida, hold_max)
    z = ind["z"]

    n_bars = len(df_a.index)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    z_valido = z.notna()
    z_vals = z.values
    valido_vals = z_valido.values

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n_bars):
        if not valido_vals[i]:
            if posicion != 0:
                barras_en_posicion += 1
            continue

        zi = z_vals[i]

        if posicion == 0:
            if zi < -umbral_entrada:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif zi > umbral_entrada:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0
        elif posicion == 1:
            barras_en_posicion += 1
            if abs(zi) < umbral_salida or barras_en_posicion >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            if abs(zi) < umbral_salida or barras_en_posicion >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto