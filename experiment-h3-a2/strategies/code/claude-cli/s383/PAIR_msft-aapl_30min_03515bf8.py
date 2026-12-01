import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "hold_max": (10, 50, "int"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    ratio = close_a / close_b
    media = ratio.rolling(window=ventana, min_periods=ventana).mean()
    desv = ratio.rolling(window=ventana, min_periods=ventana).std()
    z = (ratio - media) / desv

    # Posición dentro de la sesión (barra 0 = primera barra del día, sesión regular)
    fecha = pd.Series(ratio.index.date, index=ratio.index)
    barra_num = fecha.groupby(fecha).cumcount() if False else None

    out = pd.DataFrame(index=ratio.index)
    out["ratio"] = ratio
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    ratio = close_a / close_b
    media = ratio.rolling(window=ventana, min_periods=ventana).mean()
    desv = ratio.rolling(window=ventana, min_periods=ventana).std()
    z = (ratio - media) / desv

    # Identificar la primera barra de cada sesión para excluirla de las entradas
    fechas = pd.Series(ratio.index.date, index=ratio.index)
    es_primera_barra = fechas != fechas.shift(1)
    es_primera_barra.iloc[0] = True

    n = len(ratio)
    entradas_largo = pd.Series(False, index=ratio.index)
    entradas_corto = pd.Series(False, index=ratio.index)
    salidas_largo = pd.Series(False, index=ratio.index)
    salidas_corto = pd.Series(False, index=ratio.index)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    z_vals = z.to_numpy()
    primera_vals = es_primera_barra.to_numpy()

    for i in range(n):
        zi = z_vals[i]
        valido = not np.isnan(zi)

        if posicion == 0:
            if valido and not primera_vals[i]:
                if zi < -umbral_entrada:
                    entradas_largo.iloc[i] = True
                    posicion = 1
                    barras_en_pos = 0
                elif zi > umbral_entrada:
                    entradas_corto.iloc[i] = True
                    posicion = -1
                    barras_en_pos = 0
        else:
            barras_en_pos += 1
            salir = False
            if valido and abs(zi) < umbral_salida:
                salir = True
            elif barras_en_pos >= hold_max:
                salir = True

            if salir:
                if posicion == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto