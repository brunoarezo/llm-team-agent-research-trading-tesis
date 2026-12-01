import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_bajadas": (2, 6, "int"),
    "ma_ventana": (10, 100, "int"),
    "desvio_bps": (20, 350, "float"),
    "hold_max": (2, 20, "int"),
}


def indicators(df, n_bajadas, ma_ventana, desvio_bps, hold_max):
    close = df["close"]

    ma = close.rolling(ma_ventana).mean()
    umbral_inferior = ma * (1.0 - desvio_bps / 10000.0)

    bajada = close < close.shift(1)
    racha_bajadas = bajada.rolling(n_bajadas).sum()
    es_racha = racha_bajadas >= n_bajadas

    roll_max = close.rolling(n_bajadas).max()
    roll_min = close.rolling(n_bajadas).min()
    rango = roll_max - roll_min
    posicion_en_rango = (close - roll_min) / rango.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["umbral_inferior"] = umbral_inferior
    out["racha_bajadas"] = racha_bajadas
    out["posicion_en_rango"] = posicion_en_rango
    out["es_racha"] = es_racha.astype(float)
    return out


def generate_signals(df, n_bajadas, ma_ventana, desvio_bps, hold_max):
    close = df["close"]
    high = df["high"]

    ind = indicators(df, n_bajadas, ma_ventana, desvio_bps, hold_max)

    cond_racha = ind["es_racha"] == 1.0
    cond_bajo_ma = close < ind["umbral_inferior"]
    cond_cuartil_inferior = ind["posicion_en_rango"] <= 0.25

    entradas = (cond_racha & cond_bajo_ma & cond_cuartil_inferior).fillna(False)

    n = len(df)
    salidas = pd.Series(False, index=df.index)

    maximo_entrada = np.nan
    ma_actual = ind["ma"]
    en_posicion = False
    barra_entrada = -1

    for i in range(n):
        if en_posicion:
            barras_transcurridas = i - barra_entrada
            cierre_i = close.iloc[i]

            sale_por_maximo = cierre_i > maximo_entrada
            sale_por_ma = (not pd.isna(ma_actual.iloc[i])) and (cierre_i > ma_actual.iloc[i])
            sale_por_tiempo = barras_transcurridas >= hold_max

            if sale_por_maximo or sale_por_ma or sale_por_tiempo:
                salidas.iloc[i] = True
                en_posicion = False
            continue

        if entradas.iloc[i]:
            en_posicion = True
            barra_entrada = i
            maximo_entrada = high.iloc[i]

    return entradas, salidas