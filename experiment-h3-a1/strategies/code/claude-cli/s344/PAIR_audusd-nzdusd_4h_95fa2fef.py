import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_larga": (60, 220, "int"),
    "k_entrada": (1.5, 4.0, "float"),
    "k_salida": (0.0, 1.0, "float"),
    "hold_max": (10, 80, "int"),
}


def indicators(df_a, df_b, ventana_larga, k_entrada, k_salida, hold_max):
    common_idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[common_idx, "close"]
    close_b = df_b.loc[common_idx, "close"]

    ratio = close_a / close_b
    media_larga = ratio.rolling(window=ventana_larga, min_periods=ventana_larga).mean()
    std_larga = ratio.rolling(window=ventana_larga, min_periods=ventana_larga).std()

    desviacion = ratio - media_larga
    banda_entrada = k_entrada * std_larga
    banda_salida = k_salida * std_larga

    out = pd.DataFrame(index=common_idx)
    out["ratio"] = ratio
    out["media_larga"] = media_larga
    out["std_larga"] = std_larga
    out["desviacion"] = desviacion
    out["banda_entrada"] = banda_entrada
    out["banda_salida"] = banda_salida

    return out


def generate_signals(df_a, df_b, ventana_larga, k_entrada, k_salida, hold_max):
    ind = indicators(df_a, df_b, ventana_larga, k_entrada, k_salida, hold_max)

    ratio = ind["ratio"]
    media_larga = ind["media_larga"]
    desviacion = ind["desviacion"]
    banda_entrada = ind["banda_entrada"]
    banda_salida = ind["banda_salida"]

    n = len(ratio)
    idx = ratio.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    valido = media_larga.notna() & desviacion.notna() & banda_entrada.notna()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    ratio_vals = ratio.values
    media_vals = media_larga.values
    desv_vals = desviacion.values
    banda_ent_vals = banda_entrada.values
    banda_sal_vals = banda_salida.values
    valido_vals = valido.values

    for i in range(n):
        if not valido_vals[i]:
            continue

        d = desv_vals[i]
        banda_e = banda_ent_vals[i]
        banda_s = banda_sal_vals[i]

        if posicion == 0:
            # Spread barato: ratio muy por debajo de su media larga -> largo spread
            if d <= -banda_e:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            # Spread caro: ratio muy por encima de su media larga -> corto spread
            elif d >= banda_e:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if d >= -banda_s or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if d <= banda_s or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto