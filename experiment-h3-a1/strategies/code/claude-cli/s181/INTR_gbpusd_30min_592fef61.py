import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (11, 16, "int"),        # hora UTC de entrada, dentro del solapamiento Londres-NY
    "hora_salida": (16, 21, "int"),         # hora UTC de cierre programado, más tarde en la tarde
    "umbral_atr": (0.1, 3.0, "float"),      # múltiplo de ATR exigido al retorno acumulado
    "atr_n": (5, 30, "int"),                # nº de barras para el ATR
    "london_open_hora": (6, 10, "int"),     # hora UTC de referencia como apertura de la sesión de Londres
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    high_low = df["high"] - df["low"]
    high_pc = (df["high"] - prev_close).abs()
    low_pc = (df["low"] - prev_close).abs()
    return pd.concat([high_low, high_pc, low_pc], axis=1).max(axis=1)


def _session_open_price(df, london_open_hora):
    day = df.index.normalize()
    is_open_bar = (df.index.hour == london_open_hora) & (df.index.minute == 0)
    open_price_raw = df["close"].where(is_open_bar)
    # ffill SOLO dentro de cada día: usa exclusivamente precios ya observados
    # (la barra de apertura de Londres, cuando ya cerró) y nunca cruza a otro día.
    return open_price_raw.groupby(day).ffill()


def indicators(df, hora_entrada, hora_salida, umbral_atr, atr_n, london_open_hora):
    london_open_price = _session_open_price(df, london_open_hora)

    # Retorno acumulado desde la apertura de Londres, usando solo barras ya
    # cerradas: el close de la barra anterior frente al precio de apertura
    # de Londres (que a su vez solo usa barras pasadas del mismo día).
    price_diff = df["close"].shift(1) - london_open_price

    tr = _true_range(df)
    atr_raw = tr.rolling(atr_n, min_periods=atr_n).mean()
    atr = atr_raw.shift(1)  # ATR conocido hasta la última barra cerrada

    threshold = umbral_atr * atr

    last2_close_min = pd.concat(
        [df["close"].shift(1), df["close"].shift(2)], axis=1
    ).min(axis=1)

    out = pd.DataFrame(index=df.index)
    out["london_open_price"] = london_open_price
    out["price_diff"] = price_diff
    out["atr"] = atr
    out["threshold"] = threshold
    out["last2_close_min"] = last2_close_min
    return out


def generate_signals(df, hora_entrada, hora_salida, umbral_atr, atr_n, london_open_hora):
    ind = indicators(df, hora_entrada, hora_salida, umbral_atr, atr_n, london_open_hora)

    entry_bar = (df.index.hour == hora_entrada) & (df.index.minute == 0)
    exit_bar = (df.index.hour == hora_salida) & (df.index.minute == 0)

    valid = ind["price_diff"].notna() & ind["atr"].notna()
    entries = entry_bar & valid & (ind["price_diff"] > ind["threshold"])

    lo_hour = min(hora_entrada, hora_salida)
    hi_hour = max(hora_entrada, hora_salida)
    in_window = (df.index.hour >= lo_hour) & (df.index.hour <= hi_hour)

    stop_exit = in_window & (df["close"] < ind["last2_close_min"])

    exits = exit_bar | stop_exit

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits