import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (60, 220, "int"),
    "ventana_res": (10, 40, "int"),
    "ventana_filtro": (50, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "z_out": (0.1, 0.8, "float"),
}


def indicators(df_a, df_b, ventana, ventana_res, ventana_filtro, umbral_z, z_out):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    # Suma de logs: cancela el dólar común (eurusd y usdchf están invertidos
    # respecto al dólar), dejando el residuo eurchf implícito.
    s = log_a + log_b

    media = s.rolling(ventana, min_periods=ventana).mean()
    desv = s.rolling(ventana, min_periods=ventana).std()
    z = (s - media) / desv

    # Desviación reciente del residuo (corta) y su propia media histórica,
    # para detectar si el residuo está comprimido o en expansión.
    desv_reciente = s.rolling(ventana_res, min_periods=ventana_res).std()
    desv_media_larga = desv_reciente.rolling(
        ventana_filtro, min_periods=ventana_filtro
    ).mean()

    comprimido = desv_reciente < desv_media_larga

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = s
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["desv_reciente"] = desv_reciente
    out["desv_media_larga"] = desv_media_larga
    out["comprimido"] = comprimido
    return out


def generate_signals(df_a, df_b, ventana, ventana_res, ventana_filtro, umbral_z, z_out):
    ind = indicators(df_a, df_b, ventana, ventana_res, ventana_filtro, umbral_z, z_out)

    z = ind["z"]
    comprimido = ind["comprimido"]
    z_stop = umbral_z * 1.9

    valido = z.notna() & comprimido.notna()

    barato = valido & comprimido & (z < -umbral_z)
    caro = valido & comprimido & (z > umbral_z)

    entradas_largo = barato & (~caro)
    entradas_corto = caro & (~barato)

    z_abs = z.abs()
    salidas_largo = (z_abs < z_out) | (z_abs > z_stop)
    salidas_corto = (z_abs < z_out) | (z_abs > z_stop)

    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)
    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto