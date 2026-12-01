import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "pendiente_max": (0.02, 0.5, "float"),
    "hold_max": (10, 120, "int"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, pendiente_max, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a) - np.log(close_b)

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std(ddof=0)

    # Todo se calcula sobre la ventana hasta la barra actual y se usa
    # desplazado una barra en generate_signals para evitar look-ahead.
    z = (spread - media) / desv

    ventana_pendiente = max(int(ventana / 4), 2)
    # Pendiente de la media móvil normalizada por la desviación típica de la ventana,
    # para detectar deriva estructural del cociente.
    pendiente = (media - media.shift(ventana_pendiente)) / ventana_pendiente
    pendiente_norm = pendiente / desv

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["pendiente_norm"] = pendiente_norm
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, pendiente_max, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, pendiente_max, hold_max)

    # Desplazamos una barra: la decisión de la barra t se toma con datos
    # cerrados hasta t-1, nunca con la barra t misma.
    z_prev = ind["z"].shift(1)
    pendiente_prev = ind["pendiente_norm"].shift(1).abs()

    filtro_deriva = pendiente_prev < pendiente_max

    spread_barato = (z_prev < -umbral_entrada) & filtro_deriva
    spread_caro = (z_prev > umbral_entrada) & filtro_deriva

    cerca_de_cero = z_prev.abs() < umbral_salida

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    z_valido = z_prev.notna()
    pend_valido = pendiente_prev.notna()

    for i in range(n):
        valido = bool(z_valido.iloc[i]) and bool(pend_valido.iloc[i])

        if posicion == 0:
            if valido and spread_barato.iloc[i]:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif valido and spread_caro.iloc[i]:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        else:
            barras_en_pos += 1
            debe_salir = (valido and bool(cerca_de_cero.iloc[i])) or (barras_en_pos >= hold_max)
            if debe_salir:
                if posicion == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto