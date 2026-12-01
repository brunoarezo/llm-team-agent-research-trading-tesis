import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (300, 600, "int"),
    "umbral_z": (1.5, 3.0, "float"),
    "umbral_salida": (0.2, 0.8, "float"),
    "umbral_stop": (2.5, 4.0, "float"),
    "hold_min": (2, 12, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida, umbral_stop, hold_min):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b

    media = spread.rolling(ventana, min_periods=ventana).mean()
    desv = spread.rolling(ventana, min_periods=ventana).std()

    z = (spread - media) / desv

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida, umbral_stop, hold_min):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_salida, umbral_stop, hold_min)
    z = ind["z"]
    z_prev = z.shift(1)

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    valid = z.notna() & z_prev.notna()

    # Entrada largo spread: barra actual y previa confirmadas por debajo de -umbral_z
    cond_entrada_largo = valid & (z < -umbral_z) & (z_prev < -umbral_z)
    # Entrada corto spread: barra actual y previa confirmadas por encima de +umbral_z
    cond_entrada_corto = valid & (z > umbral_z) & (z_prev > umbral_z)

    entradas_largo = cond_entrada_largo & ~cond_entrada_corto
    entradas_corto = cond_entrada_corto & ~cond_entrada_largo

    # Salidas por reversión a la mediana
    salida_reversion = valid & (z.abs() < umbral_salida)

    # Salida forzosa: régimen sostenido fuera de umbral_stop durante hold_min barras
    fuera_stop = valid & (z.abs() > umbral_stop)
    racha_stop = fuera_stop.rolling(hold_min, min_periods=hold_min).sum() >= hold_min

    salidas_largo = salida_reversion | racha_stop
    salidas_corto = salida_reversion | racha_stop

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto