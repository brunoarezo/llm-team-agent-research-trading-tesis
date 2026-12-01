import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_bar": (2, 30, "int"),        # nº de barras de la reapertura en las que se permite entrar
    "loc_max": (0.15, 0.85, "float"),  # umbral de "cierre de viernes débil" dentro de su rango semanal
    "ma_n": (60, 1500, "int"),      # periodo de la media móvil de tendencia estructural (~ un semestre)
    "hold_bars": (3, 48, "int"),    # nº de barras que se mantiene la posición como máximo
    "sl_atr": (0.5, 4.0, "float"),  # stop en múltiplos de ATR(14) desde el precio de entrada
}


def _week_key(index):
    iso = index.isocalendar()
    return (iso.year.astype(int) * 100 + iso.week.astype(int))


def _prev_week_stats(df, week_key):
    # Estadísticos agregados por semana (máximo, mínimo, último cierre = "cierre del viernes").
    # Se calculan sobre la semana ya cerrada y se desplazan UNA semana hacia adelante,
    # de modo que solo se usan en barras de la semana SIGUIENTE (ya pasada por completo
    # respecto a esas barras) -> sin look-ahead.
    tmp = pd.DataFrame(index=df.index)
    tmp["week_key"] = week_key
    tmp["high"] = df["high"]
    tmp["low"] = df["low"]
    tmp["close"] = df["close"]

    weekly = tmp.groupby("week_key").agg(
        week_high=("high", "max"),
        week_low=("low", "min"),
        week_close_last=("close", "last"),
    ).sort_index()

    prev = weekly.shift(1)  # datos de la semana anterior, disponibles al empezar la semana actual
    prev = prev.reindex(week_key.values)
    prev.index = df.index
    return prev


def indicators(df, n_bar, loc_max, ma_n, hold_bars, sl_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    week_key = _week_key(df.index)
    prev = _prev_week_stats(df, week_key)

    week_high_prev = prev["week_high"]
    week_low_prev = prev["week_low"]
    fri_close_prev = prev["week_close_last"]

    rng = (week_high_prev - week_low_prev).replace(0, np.nan)
    loc_viernes = (fri_close_prev - week_low_prev) / rng

    bar_in_week = pd.Series(week_key, index=df.index).groupby(week_key).cumcount()

    sma = close.rolling(ma_n, min_periods=ma_n).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(14, min_periods=14).mean()

    out = pd.DataFrame(index=df.index)
    out["week_key"] = week_key.values
    out["bar_in_week"] = bar_in_week
    out["week_high_prev"] = week_high_prev
    out["week_low_prev"] = week_low_prev
    out["fri_close_prev"] = fri_close_prev
    out["loc_viernes"] = loc_viernes
    out["sma"] = sma
    out["atr14"] = atr14
    out["price_below_fri"] = close < fri_close_prev
    out["trend_ok"] = close > sma
    return out


def generate_signals(df, n_bar, loc_max, ma_n, hold_bars, sl_atr):
    ind = indicators(df, n_bar, loc_max, ma_n, hold_bars, sl_atr)
    close = df["close"].values
    n = len(df)

    week_enabled = (ind["loc_viernes"].values < loc_max)
    in_window = (ind["bar_in_week"].values < n_bar)
    price_below = ind["price_below_fri"].values
    trend_ok = ind["trend_ok"].values
    fri_close_prev = ind["fri_close_prev"].values
    atr = ind["atr14"].values

    valid = week_enabled & in_window & price_below & trend_ok

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_pos = False
    entry_i = -1
    entry_price = np.nan
    entry_atr = np.nan
    active_fri_close = np.nan

    for i in range(n):
        if not in_pos:
            if valid[i]:
                entries[i] = True
                in_pos = True
                entry_i = i
                entry_price = close[i]
                entry_atr = atr[i]
                active_fri_close = fri_close_prev[i]
        else:
            bars_held = i - entry_i
            cond_hold = bars_held >= hold_bars
            cond_recover = close[i] >= active_fri_close
            cond_sl = (close[i] - entry_price) < (-sl_atr * entry_atr)
            if cond_hold or cond_recover or cond_sl:
                exits[i] = True
                in_pos = False

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits