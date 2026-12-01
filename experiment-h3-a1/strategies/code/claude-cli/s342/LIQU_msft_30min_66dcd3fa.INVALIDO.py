import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_caida": (0.3, 3.0, "float"),
    "n_atr": (5, 30, "int"),
    "frac_rango": (0.1, 0.6, "float"),
    "sl_atr": (0.5, 4.0, "float"),
}


def _atr(df, n_atr):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(n_atr, min_periods=n_atr).mean()


def indicators(df, umbral_caida, n_atr, frac_rango, sl_atr):
    out = pd.DataFrame(index=df.index)

    dia = df.index.normalize()
    out["dia"] = dia

    atr = _atr(df, n_atr)
    out["atr"] = atr

    # open de la primera barra de cada sesion, conocido ya desde esa barra
    open_dia = df.groupby(dia)["open"].transform("first")
    out["open_dia"] = open_dia

    # caida acumulada hasta la barra actual (close actual vs open de la sesion)
    out["caida_atr"] = (open_dia - df["close"]) / atr.replace(0, np.nan)

    # rango acumulado del dia usando solo barras ya cerradas (incluye la actual)
    high_acum = df.groupby(dia)["high"].cummax()
    low_acum = df.groupby(dia)["low"].cummin()
    out["high_acum"] = high_acum
    out["low_acum"] = low_acum

    rango = (high_acum - low_acum).replace(0, np.nan)
    out["pos_en_rango"] = (df["close"] - low_acum) / rango

    # posicion de la barra dentro de la sesion (0 = primera barra)
    out["pos_barra"] = df.groupby(dia).cumcount()
    out["n_barras_dia"] = df.groupby(dia)["close"].transform("size")

    return out


def generate_signals(df, umbral_caida, n_atr, frac_rango, sl_atr):
    ind = indicators(df, umbral_caida, n_atr, frac_rango, sl_atr)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    pos_barra = ind["pos_barra"].values
    n_barras_dia = ind["n_barras_dia"].values
    caida_atr = ind["caida_atr"].values
    pos_en_rango = ind["pos_en_rango"].values
    atr_vals = ind["atr"].values
    close_vals = df["close"].values

    # indice de la antepenultima barra (donde se evalua la condicion) y
    # de la penultima (donde se entra) y la ultima (donde se cierra), por dia
    idx_antepenultima = n_barras_dia - 3
    idx_penultima = n_barras_dia - 2
    idx_ultima = n_barras_dia - 1

    cond_entrada_en_antepenultima = (
        (pos_barra == idx_antepenultima)
        & (idx_antepenultima >= 0)
        & (caida_atr >= umbral_caida)
        & (pos_en_rango <= frac_rango)
    )

    # la senal se "activa" al cerrar la antepenultima barra, y se ejecuta
    # la entrada en la barra siguiente (la penultima), identificada por
    # pos_barra == idx_penultima en esa misma fila de referencia
    señal_activada = pd.Series(cond_entrada_en_antepenultima, index=df.index)
    # desplazamos un paso (una barra, sin usar futuro: es la barra siguiente
    # a la que genero la señal, shift(1) hacia adelante en el tiempo = shift normal)
    entrada_en_penultima = señal_activada.shift(1, fill_value=False)
    # verificamos que esa barra efectivamente sea la penultima del dia
    es_penultima = pd.Series(pos_barra == idx_penultima, index=df.index)
    entries = entrada_en_penultima & es_penultima

    es_ultima = pd.Series(pos_barra == idx_ultima, index=df.index)
    exits = es_ultima.copy()

    # stop loss: mientras la posicion esta abierta (entre penultima y ultima
    # barra), si el close cae mas de sl_atr*ATR por debajo del precio de
    # entrada, se sale en esa misma barra (en la practica, la barra siguiente
    # a la entrada, que coincide con la ultima barra del dia dado el diseño)
    entry_price = np.where(entries.values, close_vals, np.nan)
    entry_price_series = pd.Series(entry_price, index=df.index)
    # propagar el precio de entrada hacia adelante solo dentro del mismo dia
    entry_price_ffill = entry_price_series.groupby(ind["dia"]).ffill()

    en_posicion = entry_price_ffill.notna() & (~entries)
    stop_hit = en_posicion & (
        close_vals < (entry_price_ffill - sl_atr * ind["atr"])
    )

    exits = exits | stop_hit

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits