import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 0.9, "float"),
    "amp_min": (0.0, 0.05, "float"),
}


def _spread_log(df_a, df_b):
    """Log-ratio entre los dos índices, alineado por índice común de fecha."""
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]
    return np.log(close_a) - np.log(close_b)


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, amp_min):
    ventana = int(round(ventana))

    s = _spread_log(df_a, df_b)
    media = s.rolling(window=ventana, min_periods=ventana).mean()
    sigma = s.rolling(window=ventana, min_periods=ventana).std()
    z = (s - media) / sigma

    out = pd.DataFrame(index=s.index)
    out["spread"] = s
    out["media"] = media
    out["sigma"] = sigma
    out["z"] = z
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, amp_min):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, amp_min)
    z = ind["z"]
    sigma = ind["sigma"]

    valido = z.notna() & sigma.notna()
    amplitud_ok = sigma > amp_min

    # Entradas: spread demasiado barato/caro y con amplitud suficiente
    # para cubrir el doble cruce (umbral_entrada > umbral_salida por
    # construcción de los rangos, así que nunca invaden la banda de salida).
    entradas_largo = valido & amplitud_ok & (z < -umbral_entrada)
    entradas_corto = valido & amplitud_ok & (z > umbral_entrada)

    # Salidas: el z-score ha vuelto a la banda central. Se reparte la banda
    # en dos mitades excluyentes por el signo de z, de forma que
    # salidas_largo y salidas_corto nunca coincidan en la misma barra.
    en_banda_salida = valido & (z.abs() < umbral_salida)
    salidas_largo = en_banda_salida & (z <= 0)
    salidas_corto = en_banda_salida & (z > 0)

    entradas_largo = entradas_largo.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto