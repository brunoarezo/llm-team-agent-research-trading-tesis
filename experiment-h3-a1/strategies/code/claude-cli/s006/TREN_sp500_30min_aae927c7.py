import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ret_umbral": (0.2, 1.5, "float"),
    "vol_window": (10, 40, "int"),
    "std_window": (20, 80, "int"),
    "barras_sesion": (8, 20, "int"),
}


def _bar_of_day(df):
    day = df.index.normalize()
    return df.groupby(day).cumcount()


def indicators(df, ret_umbral, vol_window, std_window, barras_sesion):
    close = df["close"]
    open_ = df["open"]
    low = df["low"]
    volume = df["volume"]

    day = df.index.normalize()
    bar_of_day = _bar_of_day(df)
    entry_mask = bar_of_day == 1

    # Retorno acumulado de las dos primeras barras de la sesion: solo usa
    # el open de la barra anterior (shift positivo -> pasado), nunca futuro.
    ret_2bar = close / open_.shift(1) - 1.0

    # Volumen conjunto de la barra actual y la anterior (rolling causal de 2).
    vol_2bar = volume + volume.shift(1)

    # Serie dispersa con el retorno de apertura solo en las barras de entrada
    # (segunda barra de cada sesion), preservando el orden cronologico.
    ret_en_entrada = ret_2bar.where(entry_mask)
    ret_en_entrada_compacta = ret_en_entrada.dropna()
    # Desviacion tipica de las 'std_window' sesiones PREVIAS (shift(1) excluye
    # la sesion actual, evitando cualquier fuga de datos futuros).
    std_por_sesion = (
        ret_en_entrada_compacta.rolling(std_window, min_periods=std_window)
        .std()
        .shift(1)
    )
    std_ret_2bar = std_por_sesion.reindex(df.index).ffill()

    # Mediana del volumen de apertura de las 'vol_window' sesiones PREVIAS.
    vol_en_entrada = vol_2bar.where(entry_mask)
    vol_en_entrada_compacta = vol_en_entrada.dropna()
    mediana_por_sesion = (
        vol_en_entrada_compacta.rolling(vol_window, min_periods=vol_window)
        .median()
        .shift(1)
    )
    mediana_vol_2bar = mediana_por_sesion.reindex(df.index).ffill()

    # Minimo de la barra de entrada, propagado hacia adelante solo dentro de
    # la misma sesion (ffill causal, nunca cruza a la sesion siguiente).
    low_entrada = low.where(entry_mask)
    low_entrada_ffill = low_entrada.groupby(day).ffill()

    umbral_dinamico = ret_umbral * std_ret_2bar
    fraccion_sesion = bar_of_day / float(barras_sesion)

    out = pd.DataFrame(index=df.index)
    out["bar_of_day"] = bar_of_day.astype(float)
    out["fraccion_sesion"] = fraccion_sesion
    out["ret_2bar"] = ret_2bar
    out["vol_2bar"] = vol_2bar
    out["std_ret_2bar_sesiones"] = std_ret_2bar
    out["umbral_dinamico"] = umbral_dinamico
    out["mediana_vol_2bar_sesiones"] = mediana_vol_2bar
    out["low_barra_entrada"] = low_entrada_ffill
    return out


def generate_signals(df, ret_umbral, vol_window, std_window, barras_sesion):
    ind = indicators(df, ret_umbral, vol_window, std_window, barras_sesion)
    close = df["close"]

    bar_of_day = ind["bar_of_day"]
    entry_mask = bar_of_day == 1

    cond_positivo = ind["ret_2bar"] > 0
    cond_magnitud = ind["ret_2bar"] > ind["umbral_dinamico"]
    cond_volumen = ind["vol_2bar"] > ind["mediana_vol_2bar_sesiones"]

    entries = entry_mask & cond_positivo & cond_magnitud & cond_volumen
    entries = entries.fillna(False)

    stop_invalidacion = close < ind["low_barra_entrada"]
    fin_sesion = bar_of_day >= (barras_sesion - 1)

    exits = stop_invalidacion | fin_sesion
    exits = exits.fillna(False)

    return entries.astype(bool), exits.astype(bool)