import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (30, 150, "int"),
    "pct_caida": (5.0, 30.0, "float"),
    "pct_vol": (70.0, 95.0, "float"),
    "k_vol": (0.3, 0.9, "float"),
    "n_conf": (2, 10, "int"),
}


def indicators(df, lookback, pct_caida, pct_vol, k_vol, n_conf):
    open_ = df["open"]
    close = df["close"]
    volume = df["volume"]

    ret = (close - open_) / open_

    ret_pct_thresh = ret.rolling(lookback, min_periods=lookback).quantile(pct_caida / 100.0)
    vol_pct_thresh = volume.rolling(lookback, min_periods=lookback).quantile(pct_vol / 100.0)

    bar_bajista = close < open_
    ret_extremo = ret < ret_pct_thresh
    vol_extremo = volume > vol_pct_thresh

    pico_agotamiento = bar_bajista & ret_extremo & vol_extremo

    vol_pico_prev = volume.shift(1)
    bar_alcista = close > open_

    colapso_actividad = volume < (k_vol * vol_pico_prev)

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["ret_pct_thresh"] = ret_pct_thresh
    out["vol_pct_thresh"] = vol_pct_thresh
    out["pico_agotamiento"] = pico_agotamiento.astype(float)
    out["colapso_actividad"] = colapso_actividad.astype(float)
    out["bar_alcista"] = bar_alcista.astype(float)
    out["max_conf_prev"] = close.rolling(n_conf, min_periods=n_conf).max().shift(1)
    return out


def generate_signals(df, lookback, pct_caida, pct_vol, k_vol, n_conf):
    open_ = df["open"]
    close = df["close"]
    volume = df["volume"]

    ret = (close - open_) / open_
    ret_pct_thresh = ret.rolling(lookback, min_periods=lookback).quantile(pct_caida / 100.0)
    vol_pct_thresh = volume.rolling(lookback, min_periods=lookback).quantile(pct_vol / 100.0)

    bar_bajista = close < open_
    ret_extremo = ret < ret_pct_thresh
    vol_extremo = volume > vol_pct_thresh

    pico_agotamiento_prev = (bar_bajista & ret_extremo & vol_extremo).shift(1)
    vol_pico_prev = volume.shift(1)

    bar_alcista = close > open_
    colapso_actividad = volume < (k_vol * vol_pico_prev)

    entries = (pico_agotamiento_prev & bar_alcista & colapso_actividad).fillna(False)

    max_conf_prev = close.rolling(n_conf, min_periods=n_conf).max().shift(1)
    salida_por_maximo = close > max_conf_prev
    salida_por_maximo = salida_por_maximo.fillna(False)

    exits = salida_por_maximo

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits