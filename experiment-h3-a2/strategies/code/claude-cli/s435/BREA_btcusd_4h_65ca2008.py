import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "nr_lookback": (4, 14, "int"),
    "confirm_bars": (1, 4, "int"),
    "hold_bars": (3, 24, "int"),
    "target_atr": (1.0, 3.0, "float"),
}


def indicators(df, nr_lookback, confirm_bars, hold_bars, target_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    rango = high - low

    # Mínimo estricto de los últimos nr_lookback rangos, SIN incluir la barra actual
    # en la comparación de "estricto mínimo" respecto a sí misma: usamos la ventana
    # que termina en la barra actual (incluida), comparando con su pasado.
    rolling_min_rango = rango.rolling(window=nr_lookback, min_periods=nr_lookback).min()
    es_nr = (rango == rolling_min_rango) & rango.notna() & rolling_min_rango.notna()

    nivel_disparo = high.where(es_nr)
    nivel_invalidacion = low.where(es_nr)

    # ATR(14) causal, basado solo en información hasta la barra actual
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr14 = tr.rolling(window=14, min_periods=14).mean()

    out = pd.DataFrame(index=df.index)
    out["rango"] = rango
    out["rolling_min_rango"] = rolling_min_rango
    out["es_nr"] = es_nr.astype(float)
    out["nivel_disparo"] = nivel_disparo
    out["nivel_invalidacion"] = nivel_invalidacion
    out["atr14"] = atr14
    return out


def generate_signals(df, nr_lookback, confirm_bars, hold_bars, target_atr):
    high = df["high"].values
    low = df["low"].values
    close = df["close"].values
    n = len(df)

    ind = indicators(df, nr_lookback, confirm_bars, hold_bars, target_atr)
    es_nr = ind["es_nr"].values
    nivel_disparo_arr = ind["nivel_disparo"].values
    nivel_invalidacion_arr = ind["nivel_invalidacion"].values
    atr_arr = ind["atr14"].values

    entradas = np.zeros(n, dtype=bool)
    salidas = np.zeros(n, dtype=bool)

    en_posicion = False
    nivel_pendiente = None  # (nivel_disparo, nivel_invalidacion, barras_restantes)
    entrada_idx = None
    entrada_precio = None
    nivel_invalidacion_actual = None
    target_precio = None
    barras_en_posicion = 0

    for i in range(n):
        if not en_posicion:
            # ¿Armamos un nuevo nivel? Solo si esta barra es NR.
            if es_nr[i] and not np.isnan(nivel_disparo_arr[i]):
                nivel_pendiente = (nivel_disparo_arr[i], nivel_invalidacion_arr[i], confirm_bars)
            elif nivel_pendiente is not None:
                # Decrementar vida del nivel pendiente (ya se evaluó en barras anteriores)
                pass

            # Evaluar si el cierre actual confirma el nivel pendiente
            if nivel_pendiente is not None:
                disparo, invalidacion, barras_restantes = nivel_pendiente
                if close[i] > disparo:
                    # Entrada
                    entradas[i] = True
                    en_posicion = True
                    entrada_idx = i
                    entrada_precio = close[i]
                    nivel_invalidacion_actual = invalidacion
                    atr_val = atr_arr[i]
                    if not np.isnan(atr_val):
                        target_precio = entrada_precio + target_atr * atr_val
                    else:
                        target_precio = np.inf
                    barras_en_posicion = 0
                    nivel_pendiente = None
                else:
                    barras_restantes -= 1
                    if barras_restantes <= 0:
                        nivel_pendiente = None
                    else:
                        nivel_pendiente = (disparo, invalidacion, barras_restantes)
        else:
            barras_en_posicion += 1
            salir = False
            if close[i] < nivel_invalidacion_actual:
                salir = True
            elif close[i] >= target_precio:
                salir = True
            elif barras_en_posicion >= hold_bars:
                salir = True

            if salir:
                salidas[i] = True
                en_posicion = False
                entrada_idx = None
                entrada_precio = None
                nivel_invalidacion_actual = None
                target_precio = None
                barras_en_posicion = 0

    entradas_s = pd.Series(entradas, index=df.index)
    salidas_s = pd.Series(salidas, index=df.index)
    return entradas_s, salidas_s