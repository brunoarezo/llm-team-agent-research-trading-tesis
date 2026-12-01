import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (100, 300, "int"),
    "umbral_entrada": (1.2, 2.8, "float"),
    "umbral_salida": (0.15, 0.8, "float"),
    "umbral_stop": (2.8, 4.5, "float"),
}


def _hora_cierre(idx):
    # La hora de cierre de la barra es la hora del índice + 30 minutos.
    return (idx + pd.Timedelta(minutes=30)).hour + (idx + pd.Timedelta(minutes=30)).minute / 60.0


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    spread = close_a - close_b
    media = spread.rolling(ventana, min_periods=ventana).mean()
    desv = spread.rolling(ventana, min_periods=ventana).std()
    z = (spread - media) / desv.replace(0, np.nan)

    hora_cierre = pd.Series(_hora_cierre(idx), index=idx)
    ventana_baja_liquidez = (hora_cierre >= 23.0) | (hora_cierre < 6.0)
    ventana_cierre_forzoso = (hora_cierre >= 9.0) & (hora_cierre < 9.5)

    out = pd.DataFrame(
        {
            "spread": spread,
            "media": media,
            "desv": desv,
            "z": z,
            "hora_cierre": hora_cierre,
            "ventana_baja_liquidez": ventana_baja_liquidez,
            "ventana_cierre_forzoso": ventana_cierre_forzoso,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop)
    z = ind["z"]
    valido = z.notna()

    en_ventana = ind["ventana_baja_liquidez"] & valido
    cierre_forzoso = ind["ventana_cierre_forzoso"] & valido

    entradas_largo = en_ventana & (z < -umbral_entrada)
    entradas_corto = en_ventana & (z > umbral_entrada)

    salida_reversion = valido & (z.abs() < umbral_salida)
    salida_stop = valido & (z.abs() > umbral_stop)

    salidas_largo = salida_reversion | salida_stop | cierre_forzoso
    salidas_corto = salida_reversion | salida_stop | cierre_forzoso

    # Exclusividad estricta entre entradas de largo y corto en la misma barra.
    conflicto = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~conflicto
    entradas_corto = entradas_corto & ~conflicto

    entradas_largo = entradas_largo.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto