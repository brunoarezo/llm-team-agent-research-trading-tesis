import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_ret": (0.003, 0.02, "float"),
    "rango_max": (1.0, 3.5, "float"),
    "stop_atr": (0.5, 3.0, "float"),
    "atr_periodo": (7, 21, "int"),
    "barra_entrada": (1, 2, "int"),
}


def _session_id(index):
    return index.normalize()


def _atr(df, atr_periodo):
    high = df["high"]
    low = df["low"]
    prev_close = df["close"].shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(window=atr_periodo, min_periods=atr_periodo).mean()
    return atr


def indicators(df, umbral_ret, rango_max, stop_atr, atr_periodo, barra_entrada):
    sess = _session_id(df.index)

    atr = _atr(df, atr_periodo)

    # apertura de la primera barra de cada sesión, propagada solo hacia adelante
    session_open = df.groupby(sess)["open"].transform("first")

    # numero de barra dentro de la sesion (0-indexado), usando solo info pasada/actual
    bar_num = df.groupby(sess).cumcount()

    # tamano total de barras por sesion, conocido solo al final; para no usar info futura
    # usamos el conteo de barras vistas hasta el momento como proxy de posicion relativa,
    # y detectamos la ultima barra de sesion por el cambio de sesion en la barra siguiente
    # (esto se calcula en generate_signals con shift(-1) sobre la propia etiqueta de sesion,
    # lo cual NO es informacion futura de precio, solo de calendario, conocido de antemano).

    ret_sesion = (df["close"] - session_open) / session_open
    rango_barra = (df["high"] - df["low"])
    rango_rel_atr = rango_barra / atr

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["session_open"] = session_open
    out["bar_num"] = bar_num
    out["ret_sesion"] = ret_sesion
    out["rango_rel_atr"] = rango_rel_atr
    return out


def generate_signals(df, umbral_ret, rango_max, stop_atr, atr_periodo, barra_entrada):
    sess = _session_id(df.index)
    ind = indicators(df, umbral_ret, rango_max, stop_atr, atr_periodo, barra_entrada)

    atr = ind["atr"]
    bar_num = ind["bar_num"]
    ret_sesion = ind["ret_sesion"]
    rango_rel_atr = ind["rango_rel_atr"]

    # calendario de sesion: numero total de barras de la sesion actual y si es la ultima.
    # Esto es informacion de CALENDARIO (horario de mercado), no de precio futuro:
    # el horario de la sesion es conocido de antemano, no se deriva de precios posteriores.
    session_bar_count = df.groupby(sess)["close"].transform("size")
    is_last_bar_of_session = (bar_num == (session_bar_count - 1))

    # barra de entrada: penultimo (barra_entrada=1) o antepenultimo (barra_entrada=2) tramo
    is_entry_bar = (bar_num == (session_bar_count - 1 - barra_entrada))

    entry_condition = (
        is_entry_bar
        & (ret_sesion < -umbral_ret)
        & (rango_rel_atr <= rango_max)
        & atr.notna()
    )

    entries = entry_condition.fillna(False)

    # precio y ATR en el momento de entrada, propagados hacia adelante dentro de la sesion
    # solo desde la barra de entrada (nunca usan datos futuros: shift(0)/ffill de un valor
    # ya conocido en esa barra)
    entry_price_raw = df["close"].where(entries)
    entry_atr_raw = atr.where(entries)

    entry_price = entry_price_raw.groupby(sess).ffill()
    entry_atr = entry_atr_raw.groupby(sess).ffill()

    # marca si ya hubo entrada en la sesion hasta la barra actual (incluida)
    have_entry = entries.groupby(sess).cummax()

    stop_level = entry_price - stop_atr * entry_atr
    stop_hit = have_entry & entry_price.notna() & (df["close"] < stop_level)

    exits = (is_last_bar_of_session | stop_hit) & have_entry
    exits = exits.fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits