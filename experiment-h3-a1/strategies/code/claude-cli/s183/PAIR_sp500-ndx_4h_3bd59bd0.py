import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (60, 300, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    # Spread logarítmico entre los dos índices, alineado por índice de fecha.
    spread = np.log(close_a) - np.log(close_b)

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()
    z = (spread - media) / desv

    # Amplitud reciente del residuo frente a su historia (2*ventana barras
    # pasadas, sin centrar): solo se opera cuando la volatilidad del spread
    # supera su mediana histórica, señal de que el desplazamiento cubre costes.
    desv_hist_mediana = desv.rolling(window=2 * ventana, min_periods=ventana).median()
    vol_ok = desv > desv_hist_mediana

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["desv_hist_mediana"] = desv_hist_mediana
    out["vol_ok"] = vol_ok
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max)
    z = ind["z"]
    vol_ok = ind["vol_ok"].fillna(False)

    z_prev = z.shift(1)

    # Entrada por cruce del umbral (evita reemitir la entrada en cada barra
    # mientras el z-score permanece extremo) y solo si la amplitud del
    # residuo justifica el coste de las dos patas.
    cruza_abajo = (z < -umbral_z) & (z_prev >= -umbral_z)
    cruza_arriba = (z > umbral_z) & (z_prev <= umbral_z)

    entradas_largo = (cruza_abajo & vol_ok).fillna(False)
    entradas_corto = (cruza_arriba & vol_ok).fillna(False)

    n = len(z)
    posiciones = np.arange(n)

    # Barras transcurridas desde la última entrada de cada tipo (solo usa
    # información pasada: ffill propaga el índice de la última entrada).
    idx_largo = pd.Series(np.where(entradas_largo, posiciones, np.nan), index=z.index).ffill()
    idx_corto = pd.Series(np.where(entradas_corto, posiciones, np.nan), index=z.index).ffill()

    barras_desde_largo = pd.Series(posiciones, index=z.index) - idx_largo
    barras_desde_corto = pd.Series(posiciones, index=z.index) - idx_corto

    salida_por_tiempo_largo = (barras_desde_largo >= hold_max).fillna(False)
    salida_por_tiempo_corto = (barras_desde_corto >= hold_max).fillna(False)

    z_abs_bajo = (z.abs() < umbral_salida).fillna(False)

    salidas_largo = (z_abs_bajo | salida_por_tiempo_largo).fillna(False)
    salidas_corto = (z_abs_bajo | salida_por_tiempo_corto).fillna(False)

    # Garantiza exclusividad estricta entrada-largo / entrada-corto (por
    # construcción ya lo son, se refuerza por seguridad ante empates NaN).
    entradas_corto = entradas_corto & ~entradas_largo

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto