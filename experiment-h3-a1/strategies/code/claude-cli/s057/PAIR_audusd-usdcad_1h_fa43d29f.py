import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),          # ventana para media y desviación del log-spread
    "umbral_entrada": (1.0, 3.0, "float"),  # |z| necesario para abrir posición en el spread
    "umbral_salida": (0.0, 1.5, "float"),   # |z| por debajo del cual se cierra la posición
    "hold_max": (10, 300, "int"),           # barras máximas en posición si el z-score no revierte
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max):
    """
    df_a: audusd (dólar contrapartida del oro/mineral australiano)
    df_b: usdcad (dólar contrapartida del petróleo canadiense)

    Construye el log-spread s = log(audusd) + log(usdcad). Como el USD está
    invertido entre las dos parejas (base en audusd, cotizada en usdcad), la
    suma cancela el factor dólar común y deja el diferencial materias primas
    australianas vs. canadienses.
    """
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    spread = log_a + log_b

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desviacion = spread.rolling(window=ventana, min_periods=ventana).std()

    zscore = (spread - media) / desviacion

    banda_entrada_larga = media - umbral_entrada * desviacion
    banda_entrada_corta = media + umbral_entrada * desviacion
    banda_salida_sup = media + umbral_salida * desviacion
    banda_salida_inf = media - umbral_salida * desviacion

    out = pd.DataFrame(index=spread.index)
    out["spread"] = spread
    out["media"] = media
    out["desviacion"] = desviacion
    out["zscore"] = zscore
    out["banda_entrada_larga"] = banda_entrada_larga
    out["banda_entrada_corta"] = banda_entrada_corta
    out["banda_salida_sup"] = banda_salida_sup
    out["banda_salida_inf"] = banda_salida_inf
    out["hold_max"] = hold_max

    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max):
    """
    Largo del spread = comprar audusd y vender usdcad (z muy negativo, spread
    barato). Corto del spread = vender audusd y comprar usdcad (z muy
    positivo, spread caro). Cierre por reversión de z dentro de la banda de
    salida, o por tiempo si se supera hold_max barras sin revertir.
    """
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max)
    z = ind["zscore"]

    idx = z.index
    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    z_values = z.values

    for i in range(len(z_values)):
        zi = z_values[i]

        if math.isnan(zi):
            continue

        if position == 0:
            if zi < -umbral_entrada:
                entradas_largo.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif zi > umbral_entrada:
                entradas_corto.iloc[i] = True
                position = -1
                bars_in_pos = 0

        elif position == 1:
            bars_in_pos += 1
            if abs(zi) < umbral_salida or bars_in_pos >= hold_max:
                salidas_largo.iloc[i] = True
                position = 0
                bars_in_pos = 0

        elif position == -1:
            bars_in_pos += 1
            if abs(zi) < umbral_salida or bars_in_pos >= hold_max:
                salidas_corto.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto