import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_entrada": (15, 60, "int"),
    "n_salida": (5, 30, "int"),
    "atr_periodo": (10, 30, "int"),
    "k_max_rango": (1.0, 4.0, "float"),
    "m_stop_atr": (1.0, 5.0, "float"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, n_entrada, n_salida, atr_periodo, k_max_rango, m_stop_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    donchian_high_entrada = high.shift(1).rolling(window=n_entrada, min_periods=n_entrada).max()
    donchian_low_salida = low.shift(1).rolling(window=n_salida, min_periods=n_salida).min()

    tr = _true_range(df)
    atr = tr.rolling(window=atr_periodo, min_periods=atr_periodo).mean()

    rango_barra = high - low
    max_rango_permitido = k_max_rango * atr

    stop_price = close - m_stop_atr * atr

    out = pd.DataFrame(index=df.index)
    out["donchian_high_entrada"] = donchian_high_entrada
    out["donchian_low_salida"] = donchian_low_salida
    out["atr"] = atr
    out["rango_barra"] = rango_barra
    out["max_rango_permitido"] = max_rango_permitido
    out["stop_price"] = stop_price
    return out


def generate_signals(df, n_entrada, n_salida, atr_periodo, k_max_rango, m_stop_atr):
    ind = indicators(df, n_entrada, n_salida, atr_periodo, k_max_rango, m_stop_atr)
    close = df["close"]

    ruptura_alcista = close > ind["donchian_high_entrada"]
    rango_no_excesivo = ind["rango_barra"] <= ind["max_rango_permitido"]

    entradas = (ruptura_alcista & rango_no_excesivo).fillna(False)

    salida_canal = close < ind["donchian_low_salida"]

    entry_price = close.where(entradas).ffill()
    atr_en_entrada = ind["atr"].where(entradas).ffill()
    stop_nivel = entry_price - m_stop_atr * atr_en_entrada
    salida_stop = close < stop_nivel

    salidas = (salida_canal | salida_stop).fillna(False)

    return entradas, salidas