import pandas as pd
import numpy as np

PARAM_SPACE = {
    "day_lookback": (2, 12, "int"),
    "exit_lookback": (3, 12, "int"),
    "vol_mult": (1.0, 1.9, "float"),
}


def indicators(df, day_lookback, exit_lookback, vol_mult):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    # Barras por dia de sesion (para desplazar el nivel por dias completos, no por barras)
    day = pd.Series(df.index.date, index=df.index)
    bars_per_day = day.groupby(day).transform("count")
    # usamos el numero de barras del dia actual como aproximacion estable de la cadencia intradía
    typical_bpd = int(bars_per_day.median()) if len(bars_per_day) else 1
    typical_bpd = max(typical_bpd, 1)

    shift_bars = day_lookback * typical_bpd

    # Maximo de los high de los `day_lookback` dias habiles anteriores COMPLETOS,
    # fijado antes de abrir: se desplaza el high en `shift_bars` barras y se toma
    # el maximo rolling sobre una ventana de ese mismo tamaño.
    prior_high_level = high.shift(shift_bars).rolling(window=shift_bars, min_periods=shift_bars).max()

    # Mediana de volumen de las ultimas 40 barras (excluyendo la barra actual)
    vol_median_40 = volume.shift(1).rolling(window=40, min_periods=40).median()
    vol_ratio = volume / vol_median_40

    # Primera barra de la sesion: la fecha de la barra difiere de la fecha de la barra previa
    prev_day = day.shift(1)
    is_first_bar_of_session = (day != prev_day)

    # Canal inferior de salida: minimo de los low de las ultimas `exit_lookback` barras,
    # desplazado una barra para no usar el low de la barra actual.
    exit_channel_low = low.shift(1).rolling(window=exit_lookback, min_periods=exit_lookback).min()

    out = pd.DataFrame(index=df.index)
    out["prior_high_level"] = prior_high_level
    out["vol_ratio"] = vol_ratio
    out["is_first_bar_of_session"] = is_first_bar_of_session.astype(float)
    out["exit_channel_low"] = exit_channel_low
    return out


def generate_signals(df, day_lookback, exit_lookback, vol_mult):
    ind = indicators(df, day_lookback, exit_lookback, vol_mult)
    close = df["close"]

    not_first_bar = ind["is_first_bar_of_session"] == 0.0
    breakout = close > ind["prior_high_level"]
    vol_ok = ind["vol_ratio"] > vol_mult

    entries = not_first_bar & breakout & vol_ok
    exits = close < ind["exit_channel_low"]

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits