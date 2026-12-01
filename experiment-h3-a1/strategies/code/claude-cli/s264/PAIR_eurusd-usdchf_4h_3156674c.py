import pandas as pd
import numpy as np

# Estrategia de reversion a la media sobre el spread sintetico eurchf
# construido como suma de log-precios de eurusd (A) y usdchf (B), ya que
# usdchf esta invertido respecto al euro: log(eurusd) + log(usdchf) ~ -log(eurchf)
# salvo una constante. El SNB ancla eurchf en el tiempo, por lo que el
# residuo revierte con una media de referencia larga (ancla trimestral).

PARAM_SPACE = {
    "ventana": (100, 700, "int"),      # ventana para media/desv del spread (ancla larga, ~trimestral en 4h)
    "z_entrada": (1.0, 3.0, "float"),  # umbral de z-score para abrir el spread
    "z_salida": (0.1, 1.0, "float"),   # umbral de z-score para cerrar el spread
    "hold_max": (20, 300, "int"),      # barras maximas en posicion antes de forzar salida
}


def indicators(df_a, df_b, ventana, z_entrada, z_salida, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    idx = close_a.index.intersection(close_b.index)
    close_a = close_a.loc[idx]
    close_b = close_b.loc[idx]

    # spread = log(eurusd) + log(usdchf), residuo aproximado de eurchf
    spread = np.log(close_a) + np.log(close_b)

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()
    z = (spread - media) / desv

    out = pd.DataFrame(
        {
            "spread": spread,
            "media": media,
            "desv": desv,
            "z": z,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, ventana, z_entrada, z_salida, hold_max):
    ind = indicators(df_a, df_b, ventana, z_entrada, z_salida, hold_max)
    z = ind["z"]
    idx = z.index
    n = len(z)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.values

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            # sin suficiente historia todavia para calcular z de forma fiable
            continue

        if posicion == 0:
            if zi < -z_entrada:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif zi > z_entrada:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0

        elif posicion == 1:
            barras_en_posicion += 1
            if zi > -z_salida or barras_en_posicion >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

        elif posicion == -1:
            barras_en_posicion += 1
            if zi < z_salida or barras_en_posicion >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto