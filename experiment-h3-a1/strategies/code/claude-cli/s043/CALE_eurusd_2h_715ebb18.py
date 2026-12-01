import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_ini": (4, 12, "int"),      # hora UTC de arranque de la sesión europea a vigilar
    "dias_modo": (0, 1, "int"),      # 0 = solo lunes ; 1 = lunes y martes
    "sma_n": (10, 100, "int"),       # periodo de la media móvil de tendencia estructural
    "gap_k": (0.5, 3.0, "float"),    # múltiplo de ATR24 que define el gap bajista máximo tolerado
    "hold_bars": (1, 8, "int"),      # barras de 2h que dura la ventana de flujo europeo
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    hl = df["high"] - df["low"]
    hc = (df["high"] - prev_close).abs()
    lc = (df["low"] - prev_close).abs()
    tr = pd.concat([hl, hc, lc], axis=1).max(axis=1)
    return tr


def _prev_session_return(df):
    # Rendimiento de la sesión diaria previa COMPLETA (open->close del día anterior),
    # mapeado de forma causal a cada barra intradía del día actual.
    day_key = df.index.normalize()
    day_open = df.groupby(day_key)["open"].first()
    day_close = df.groupby(day_key)["close"].last()
    day_ret = (day_close - day_open) / day_open
    prev_day_ret = day_ret.shift(1)  # sesión anterior, ya cerrada al momento de operar hoy
    mapped = prev_day_ret.reindex(day_key)
    mapped.index = df.index
    return mapped


def indicators(df, hora_ini, dias_modo, sma_n, gap_k, hold_bars):
    close = df["close"]

    sma = close.rolling(sma_n, min_periods=sma_n).mean()

    tr = _true_range(df)
    atr = tr.rolling(24, min_periods=24).mean()
    atr_pct = atr / close

    prev_day_return = _prev_session_return(df)

    gap_threshold = -gap_k * atr_pct
    close_vs_sma_pct = (close - sma) / sma

    hour = pd.Series(df.index.hour, index=df.index)
    dow = pd.Series(df.index.dayofweek, index=df.index)

    cond_hora = (hour >= hora_ini).astype(float)
    day_key = df.index.normalize()
    cum_cond = pd.Series(cond_hora.values, index=df.index).groupby(day_key).cumsum()
    first_hour_bar = ((cond_hora == 1.0) & (cum_cond == 1.0)).astype(float)

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["atr_pct"] = atr_pct
    out["prev_day_return"] = prev_day_return
    out["gap_threshold"] = gap_threshold
    out["close_vs_sma_pct"] = close_vs_sma_pct
    out["hour"] = hour.astype(float)
    out["dayofweek"] = dow.astype(float)
    out["first_hour_bar"] = first_hour_bar
    return out


def generate_signals(df, hora_ini, dias_modo, sma_n, gap_k, hold_bars):
    ind = indicators(df, hora_ini, dias_modo, sma_n, gap_k, hold_bars)

    dias_modo_i = int(round(dias_modo))
    dias_validos_set = {0} if dias_modo_i <= 0 else {0, 1}  # 0=lunes, 1=martes

    dow = pd.Series(df.index.dayofweek, index=df.index)
    dias_validos = dow.isin(dias_validos_set)

    first_hour_bar = ind["first_hour_bar"] == 1.0
    trend_ok = df["close"] > ind["sma"]
    gap_ok = ind["prev_day_return"] >= ind["gap_threshold"]

    entries = (first_hour_bar & dias_validos & trend_ok & gap_ok).fillna(False)

    hold_bars_i = int(round(hold_bars))
    exits = entries.shift(hold_bars_i, fill_value=False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits