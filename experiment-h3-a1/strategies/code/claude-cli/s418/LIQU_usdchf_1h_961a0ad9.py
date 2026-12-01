import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "impulso_barras": (2, 5, "int"),
    "pct_desplazamiento": (5, 20, "float"),
    "ventana_dist": (250, 750, "int"),
    "hold_bars": (3, 12, "int"),
}


def indicators(df, impulso_barras, pct_desplazamiento, ventana_dist, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    # Retorno acumulado de las ultimas impulso_barras barras cerradas
    ret_impulso = close / close.shift(impulso_barras) - 1.0

    # Distribucion historica (sin barra actual, ventana_dist barras previas)
    ret_impulso_prev = ret_impulso.shift(1)
    rolling_min_window = max(ventana_dist, impulso_barras * 2)
    percentil_umbral = ret_impulso_prev.rolling(rolling_min_window).quantile(
        pct_desplazamiento / 100.0
    )

    # Suma de volumen de tics de las ultimas impulso_barras barras
    vol_impulso = volume.rolling(impulso_barras).sum()
    vol_impulso_prev = vol_impulso.shift(1)
    mediana_vol = vol_impulso_prev.rolling(rolling_min_window).median()

    # Posicion del cierre dentro del rango de la ultima barra (tercio inferior)
    rango = (high - low).replace(0, np.nan)
    posicion_cierre = (close - low) / rango

    # Maximo de las impulso_barras barras del desplazamiento (para la salida),
    # calculado con barras ya cerradas y desplazado una barra antes de usarse
    max_impulso = high.rolling(impulso_barras).max()

    out = pd.DataFrame(index=df.index)
    out["ret_impulso"] = ret_impulso
    out["percentil_umbral"] = percentil_umbral
    out["vol_impulso"] = vol_impulso
    out["mediana_vol"] = mediana_vol
    out["posicion_cierre"] = posicion_cierre
    out["max_impulso"] = max_impulso

    return out


def generate_signals(df, impulso_barras, pct_desplazamiento, ventana_dist, hold_bars):
    ind = indicators(df, impulso_barras, pct_desplazamiento, ventana_dist, hold_bars)

    # Condicion 1: desplazamiento a la baja inusual, usando dato ya desplazado
    cond_desplazamiento = ind["ret_impulso"].shift(1) < ind["percentil_umbral"]

    # Condicion 2: volumen de tics por debajo de su mediana, dato desplazado
    cond_volumen_bajo = ind["vol_impulso"].shift(1) < ind["mediana_vol"]

    # Condicion 3: cierre en el tercio inferior del rango de la barra previa
    cond_cierre_bajo = ind["posicion_cierre"].shift(1) <= (1.0 / 3.0)

    entries = cond_desplazamiento & cond_volumen_bajo & cond_cierre_bajo
    entries = entries.fillna(False)

    # Nivel de maximo a superar para la salida por reversion, usando dato
    # desplazado para no usar informacion de la barra actual
    max_desplazamiento = ind["max_impulso"].shift(1)

    close = df["close"]
    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_vals = close.to_numpy()
    max_vals = max_desplazamiento.to_numpy()

    for idx in entry_idx:
        limite = min(idx + hold_bars, n - 1)
        salida_marcada = False
        for j in range(idx + 1, limite + 1):
            if not np.isnan(max_vals[j]) and close_vals[j] > max_vals[j]:
                exits.iloc[j] = True
                salida_marcada = True
                break
        if not salida_marcada:
            exits.iloc[limite] = True

    return entries, exits