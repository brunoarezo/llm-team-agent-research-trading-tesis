import numpy as np
import pandas as pd
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "stop_mult": (1.3, 3.0, "float"),
}


def indicators(df_a, df_b, ventana, umbral_z, stop_mult):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desvio = spread.rolling(window=ventana, min_periods=ventana).std(ddof=0)
    desvio_seguro = desvio.replace(0.0, np.nan)
    z = (spread - media) / desvio_seguro

    out = pd.DataFrame(
        {
            "spread": spread,
            "media": media,
            "desvio": desvio,
            "z": z,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, stop_mult):
    ind = indicators(df_a, df_b, ventana, umbral_z, stop_mult)
    idx = df_a.index
    n = len(idx)

    z = ind["z"].to_numpy()
    dow = idx.dayofweek.to_numpy()   # lunes=0 ... viernes=4
    hour = idx.hour.to_numpy()

    ventana_viernes = (dow == 4) & (hour >= 14) & (hour <= 21)
    lunes_1600 = (dow == 0) & (hour >= 16)

    entrada_larga = np.zeros(n, dtype=bool)
    salida_larga = np.zeros(n, dtype=bool)
    entrada_corta = np.zeros(n, dtype=bool)
    salida_corta = np.zeros(n, dtype=bool)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread

    for i in range(n):
        zi = z[i]
        if math.isnan(zi):
            continue

        if posicion == 0:
            if ventana_viernes[i]:
                if zi < -umbral_z:
                    entrada_larga[i] = True
                    posicion = 1
                elif zi > umbral_z:
                    entrada_corta[i] = True
                    posicion = -1

        elif posicion == 1:
            stop = zi < -stop_mult * umbral_z
            reversion = zi >= 0.0
            vencimiento = lunes_1600[i]
            if stop or reversion or vencimiento:
                salida_larga[i] = True
                posicion = 0

        elif posicion == -1:
            stop = zi > stop_mult * umbral_z
            reversion = zi <= 0.0
            vencimiento = lunes_1600[i]
            if stop or reversion or vencimiento:
                salida_corta[i] = True
                posicion = 0

    entradas_largo = pd.Series(entrada_larga, index=idx)
    salidas_largo = pd.Series(salida_larga, index=idx)
    entradas_corto = pd.Series(entrada_corta, index=idx)
    salidas_corto = pd.Series(salida_corta, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto