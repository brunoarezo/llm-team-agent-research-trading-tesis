import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_vol": (10, 60, "int"),        # ventana para estimar la volatilidad de los retornos de 30min
    "k_ndx": (1.0, 4.0, "float"),    # nº de desviaciones típicas que debe caer ndx para considerarse dislocación
    "k_spx": (0.1, 2.0, "float"),    # nº de desviaciones típicas que el sp500 puede caer sin invalidar el filtro
    "hold_bars": (2, 20, "int"),     # nº máximo de barras en la posición
    "stop_frac": (0.002, 0.03, "float"),  # fracción por debajo del mínimo de la barra señal que actúa como stop
}


def indicators(df_a, df_b, n_vol, k_ndx, k_spx, hold_bars, stop_frac):
    # df_a = ndx, df_b = sp500
    close_a = df_a["close"]
    high_a = df_a["high"]
    low_a = df_a["low"]

    close_b = df_b["close"]

    ret_a = np.log(close_a / close_a.shift(1))
    ret_b = np.log(close_b / close_b.shift(1))

    # desviación típica calculada con barras PREVIAS (excluye la barra actual)
    vol_a = ret_a.rolling(n_vol, min_periods=n_vol).std().shift(1)
    vol_b = ret_b.rolling(n_vol, min_periods=n_vol).std().shift(1)

    z_a = ret_a / vol_a
    z_b = ret_b / vol_b

    rango = (high_a - low_a).replace(0.0, np.nan)
    pos_en_rango = (close_a - low_a) / rango

    umbral_ndx = -k_ndx * vol_a
    umbral_spx = -k_spx * vol_b

    out = pd.DataFrame(
        {
            "ret_ndx": ret_a,
            "ret_spx": ret_b,
            "vol_ndx": vol_a,
            "vol_spx": vol_b,
            "z_ndx": z_a,
            "z_spx": z_b,
            "pos_en_rango": pos_en_rango,
            "umbral_ndx": umbral_ndx,
            "umbral_spx": umbral_spx,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, n_vol, k_ndx, k_spx, hold_bars, stop_frac):
    ind = indicators(df_a, df_b, n_vol, k_ndx, k_spx, hold_bars, stop_frac)

    open_a = df_a["open"]
    close_a = df_a["close"]
    low_a = df_a["low"]

    condicion_entrada = (
        (ind["ret_ndx"] < ind["umbral_ndx"])
        & (ind["ret_spx"] > ind["umbral_spx"])
        & (ind["pos_en_rango"] <= 0.25)
    ).fillna(False)

    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)  # estrategia solo-largo: nunca se usa
    salidas_corto = pd.Series(False, index=idx)   # estrategia solo-largo: nunca se usa

    en_posicion = False
    barra_open_senal = np.nan
    barra_low_senal = np.nan
    barras_en_posicion = 0

    cond_arr = condicion_entrada.to_numpy()
    open_arr = open_a.to_numpy()
    close_arr = close_a.to_numpy()
    low_arr = low_a.to_numpy()

    for t in range(n):
        if not en_posicion:
            if cond_arr[t]:
                entradas_largo.iloc[t] = True
                en_posicion = True
                barra_open_senal = open_arr[t]
                barra_low_senal = low_arr[t]
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            reversion = close_arr[t] > barra_open_senal
            limite_tiempo = barras_en_posicion >= hold_bars
            nivel_stop = barra_low_senal * (1.0 - stop_frac)
            stop_tocado = close_arr[t] < nivel_stop

            if reversion or limite_tiempo or stop_tocado:
                salidas_largo.iloc[t] = True
                en_posicion = False
                barra_open_senal = np.nan
                barra_low_senal = np.nan
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto