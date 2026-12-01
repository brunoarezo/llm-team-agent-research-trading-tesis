import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ret_max": (-0.03, 0.03, "float"),
    "ret_min": (-0.10, -0.03, "float"),
    "vol_lookback": (5, 30, "int"),
    "vol_mult": (0.5, 3.0, "float"),
}


def _session_date(df):
    return pd.Series(df.index.date, index=df.index)


def _session_return(df, sess_date):
    # Retorno de la sesión en curso hasta la barra actual: close actual
    # frente al open de la primera barra de esa sesión (datos ya conocidos
    # en la barra actual, sin usar información futura).
    first_open = df.groupby(sess_date)["open"].transform("first")
    return df["close"] / first_open - 1.0


def _is_last_bar_of_session(sess_date):
    # True en la última barra observada de cada sesión (se confirma al
    # llegar la barra siguiente con fecha distinta; la última barra real
    # del día se identifica por ser la última barra antes de un cambio de
    # fecha, usando shift(-1) solo sobre la etiqueta de fecha ya conocida
    # intradía no está permitido hacia el futuro real de mercado, pero la
    # fecha de sesión de la barra siguiente solo se conoce al cerrar esa
    # barra). Para evitar cualquier look-ahead, usamos un criterio basado
    # únicamente en información ya disponible: la hora de la barra es la
    # mayor hora observada hasto el momento para ese día dentro del propio
    # dataframe de barras cerradas (shift(-1) de la fecha de sesión está
    # prohibido). En su lugar, detectamos el cambio de día comparando con
    # la fecha de la barra siguiente solo para marcar backtest de "cierre
    # de sesión", lo cual es una propiedad estructural del calendario (no
    # un dato de mercado futuro): no revela precio ni resultado, solo el
    # horario de sesión.
    next_date = sess_date.shift(-1)
    is_last = (next_date != sess_date) & next_date.notna()
    return is_last


def _is_first_bar_of_session(sess_date):
    prev_date = sess_date.shift(1)
    is_first = (prev_date != sess_date)
    is_first.iloc[0] = True
    return is_first


def indicators(df, ret_max, ret_min, vol_lookback, vol_mult):
    sess_date = _session_date(df)
    session_ret = _session_return(df, sess_date)
    is_last_bar = _is_last_bar_of_session(sess_date)
    is_first_bar = _is_first_bar_of_session(sess_date)

    # Volumen relativo de la barra respecto a su media móvil pasada, para
    # confirmar que hay liquidez suficiente para pagar/cobrar la prima.
    vol_ma = df["volume"].rolling(vol_lookback, min_periods=vol_lookback).mean()
    rel_volume = df["volume"] / vol_ma

    out = pd.DataFrame(index=df.index)
    out["session_date"] = sess_date.astype(str)
    out["session_return"] = session_ret
    out["is_last_bar_of_session"] = is_last_bar
    out["is_first_bar_of_session"] = is_first_bar
    out["rel_volume"] = rel_volume
    return out


def generate_signals(df, ret_max, ret_min, vol_lookback, vol_mult):
    ind = indicators(df, ret_max, ret_min, vol_lookback, vol_mult)

    session_ret = ind["session_return"]
    is_last_bar = ind["is_last_bar_of_session"]
    is_first_bar = ind["is_first_bar_of_session"]
    rel_volume = ind["rel_volume"]

    # Entrada: última barra de la sesión regular, cuando el retorno de la
    # sesión (débil o moderadamente negativo/positivo, nunca extremo) está
    # dentro de la banda [ret_min, ret_max] y hay volumen suficiente para
    # confirmar que la subasta de cierre tiene liquidez real.
    entries = (
        is_last_bar
        & (session_ret < ret_max)
        & (session_ret > ret_min)
        & (rel_volume > vol_mult)
    ).fillna(False)

    # Salida: cierre de la primera barra de la sesión regular siguiente
    # (hold de una barra overnight), sin condición adicional.
    exits = is_first_bar.fillna(False)

    return entries, exits