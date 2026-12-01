import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),           # ventana para media/desv movil del spread (log AUDJPY - log EURJPY)
    "umbral_z": (1.0, 3.0, "float"),       # umbral de entrada en desviaciones estandar del z-score
    "umbral_salida": (0.1, 1.5, "float"),  # umbral de salida por reversion (|z| por debajo de esto)
    "max_barras": (5, 200, "int"),         # tiempo maximo en posicion antes de forzar salida
    "ventana_filtro": (100, 750, "int"),   # ventana para el percentil 90 rolling de la volatilidad del spread
}


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida, max_barras, ventana_filtro):
    """
    df_a: audjpy, df_b: eurjpy.
    El yen es comun a ambas patas y se cancela en el spread logaritmico,
    dejando un diferencial AUD vs EUR que es mas estacionario que cada
    cruce por separado.
    """
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a) - np.log(close_b)

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()
    zscore = (spread - media) / desv

    # Percentil 90 rolling (causal) de la propia volatilidad del spread:
    # sirve para detectar dislocaciones estructurales (no reversion mecanica)
    # y evitar entrar cuando la desviacion movil esta anormalmente alta.
    desv_p90 = desv.rolling(window=ventana_filtro, min_periods=ventana_filtro).quantile(0.9)

    out = pd.DataFrame(
        {
            "spread": spread,
            "spread_media": media,
            "spread_desv": desv,
            "zscore": zscore,
            "desv_percentil90": desv_p90,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida, max_barras, ventana_filtro):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_salida, max_barras, ventana_filtro)

    zscore = ind["zscore"]
    desv = ind["spread_desv"]
    desv_p90 = ind["desv_percentil90"]

    # Filtro: solo operar cuando la volatilidad del spread NO esta en su
    # decil superior reciente (evita entrar en plena dislocacion estructural).
    filtro_ok = desv < desv_p90

    index = df_a.index
    n = len(index)

    long_entries = pd.Series(False, index=index)
    long_exits = pd.Series(False, index=index)
    short_entries = pd.Series(False, index=index)
    short_exits = pd.Series(False, index=index)

    z_vals = zscore.to_numpy()
    filtro_vals = filtro_ok.to_numpy()

    position = 0  # 0 = plano, 1 = largo spread (compra A / vende B), -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        z = z_vals[i]
        ok_filtro = bool(filtro_vals[i])

        if np.isnan(z):
            continue

        if position == 0:
            if z < -umbral_z and ok_filtro:
                position = 1
                barras_en_posicion = 0
                long_entries.iloc[i] = True
            elif z > umbral_z and ok_filtro:
                position = -1
                barras_en_posicion = 0
                short_entries.iloc[i] = True

        elif position == 1:
            barras_en_posicion += 1
            if abs(z) < umbral_salida or barras_en_posicion >= max_barras:
                long_exits.iloc[i] = True
                position = 0
                barras_en_posicion = 0

        elif position == -1:
            barras_en_posicion += 1
            if abs(z) < umbral_salida or barras_en_posicion >= max_barras:
                short_exits.iloc[i] = True
                position = 0
                barras_en_posicion = 0

    return long_entries, long_exits, short_entries, short_exits