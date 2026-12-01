import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_stop": (2.5, 5.0, "float"),
    "hold_max": (10, 80, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, umbral_stop, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a) - np.log(close_b)
    media = spread.rolling(ventana, min_periods=ventana).mean()
    desv = spread.rolling(ventana, min_periods=ventana).std()
    z = (spread - media) / desv

    n_largo = ventana * 3
    desv_mediana = desv.rolling(n_largo, min_periods=ventana).median()
    amplitud_suficiente = desv > desv_mediana

    idx = spread.index
    es_primera_barra = pd.Series(False, index=idx)
    fechas = pd.Series(idx.date, index=idx)
    es_primera_barra[:] = fechas.values != fechas.shift(1).values

    out = pd.DataFrame(index=idx)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["desv_mediana"] = desv_mediana
    out["amplitud_suficiente"] = amplitud_suficiente
    out["es_primera_barra"] = es_primera_barra
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_stop, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_stop, hold_max)
    z = ind["z"]
    amplitud_suficiente = ind["amplitud_suficiente"]
    es_primera_barra = ind["es_primera_barra"]

    idx = z.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    valido = z.notna() & amplitud_suficiente.notna()

    z_vals = z.values
    valido_vals = valido.values
    amplitud_vals = amplitud_suficiente.values
    primera_vals = es_primera_barra.values

    posicion = 0  # 0 sin posicion, 1 largo, -1 corto
    barras_en_pos = 0

    for i in range(n):
        if not valido_vals[i]:
            if posicion == 1:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
            elif posicion == -1:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
            continue

        zi = z_vals[i]

        if posicion == 1:
            barras_en_pos += 1
            if zi >= 0.0 or zi <= -umbral_stop or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if zi <= 0.0 or zi >= umbral_stop or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

        if posicion == 0:
            if primera_vals[i]:
                continue
            if not amplitud_vals[i]:
                continue
            if zi <= -umbral_z:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif zi >= umbral_z:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto