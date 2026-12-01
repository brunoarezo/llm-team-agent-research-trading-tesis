import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (600, 1200, "int"),
    "umbral_z_entrada": (1.0, 3.0, "float"),
    "umbral_z_salida": (0.1, 1.0, "float"),
    "umbral_z_stop": (3.0, 6.0, "float"),
}


def indicators(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, umbral_z_stop):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()

    z = (spread - media) / desv

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["ventana_completa"] = spread.rolling(window=ventana, min_periods=ventana).count() >= ventana
    return out


def generate_signals(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, umbral_z_stop):
    ind = indicators(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, umbral_z_stop)
    z = ind["z"]
    completa = ind["ventana_completa"].fillna(False)

    z_valido = z.where(completa)

    entradas_largo = (z_valido < -umbral_z_entrada) & completa
    entradas_corto = (z_valido > umbral_z_entrada) & completa

    # Salidas por reversión hacia la media o por ruptura estructural (stop)
    salidas_largo = completa & ((z_valido > -umbral_z_salida) | (z_valido < -umbral_z_stop))
    salidas_corto = completa & ((z_valido < umbral_z_salida) | (z_valido > umbral_z_stop))

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    # Garantizar exclusividad estricta entre entrada largo y entrada corto
    conflicto = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~conflicto
    entradas_corto = entradas_corto & ~conflicto

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto