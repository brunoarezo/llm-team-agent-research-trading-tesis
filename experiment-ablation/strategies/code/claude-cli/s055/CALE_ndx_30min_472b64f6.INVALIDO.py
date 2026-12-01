import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "atr_period": (5, 30, "int"),      # ATR diario (idea: 14)
    "atr_mult": (0.1, 1.0, "float"),   # umbral sobre ATR diario (idea: 0.4)
    "vol_lookback": (10, 40, "int"),   # barras previas a la misma hora (idea: 20)
    "reserve_bars": (1, 4, "int"),     # nº de barras finales reservadas tras la señal (idea: 2)
}


def _session_date(df):
    return df.index.normalize()


def _daily_atr_prev(df, atr_period, session_date):
    # Construye barras diarias OHLC a partir de las barras intradía y calcula
    # el ATR diario. Se desplaza un día para usar solo días YA CERRADOS
    # (evita mirar el rango de la sesión que todavía está en curso).
    daily = (
        df.groupby(session_date)
        .agg(open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"))
        .sort_index()
    )
    prev_close = daily["close"].shift(1)
    tr = pd.concat(
        [
            daily["high"] - daily["low"],
            (daily["high"] - prev_close).abs(),
            (daily["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_period, min_periods=atr_period).mean()
    return atr.shift(1)


def _rank_from_end(df, session_date):
    # 0 = última barra de la sesión, 1 = penúltima, 2 = antepenúltima, ...
    return df.groupby(session_date).cumcount(ascending=False)


def indicators(df, atr_period, atr_mult, vol_lookback, reserve_bars):
    session_date = _session_date(df)

    # Retorno acumulado del día EN PUNTOS (mismas unidades que el ATR diario,
    # que también está en puntos: comparar un retorno en % contra un ATR en
    # puntos es lo que impedía que la señal disparase nunca).
    day_open = df.groupby(session_date)["open"].transform("first")
    cum_ret_price = df["close"] - day_open

    # ATR diario del día anterior (ya cerrado), propagado a cada barra intradía.
    atr_prev_daily = _daily_atr_prev(df, atr_period, session_date)
    atr_daily_prev = pd.Series(atr_prev_daily.reindex(session_date).to_numpy(), index=df.index)

    # Volumen de tics vs. su media de las `vol_lookback` barras previas A LA
    # MISMA HORA DEL DÍA (excluyendo la barra actual con shift(1)).
    bar_time = df.index.strftime("%H:%M")
    vol_avg_time = df.groupby(bar_time)["volume"].transform(
        lambda s: s.rolling(vol_lookback, min_periods=vol_lookback).mean().shift(1)
    )

    rank_from_end = _rank_from_end(df, session_date)

    out = pd.DataFrame(index=df.index)
    out["cum_ret_price"] = cum_ret_price
    out["atr_daily_prev"] = atr_daily_prev
    out["atr_threshold"] = atr_mult * atr_daily_prev
    out["volume_tick"] = df["volume"]
    out["vol_avg_time"] = vol_avg_time
    out["rank_from_end"] = rank_from_end.astype(float)
    return out


def generate_signals(df, atr_period, atr_mult, vol_lookback, reserve_bars):
    ind = indicators(df, atr_period, atr_mult, vol_lookback, reserve_bars)
    session_date = _session_date(df)
    rank_from_end = _rank_from_end(df, session_date)

    # Barra de señal: la última barra completa ANTES de las `reserve_bars`
    # barras finales de la sesión (reserve_bars=2 -> antepenúltima barra).
    signal_bar = rank_from_end == reserve_bars
    # Barra de salida: siempre la última barra de la sesión, sin excepción.
    exit_bar = rank_from_end == 0

    momentum_ok = ind["cum_ret_price"] > ind["atr_threshold"]
    volume_ok = ind["volume_tick"] > ind["vol_avg_time"]

    entries = (signal_bar & momentum_ok & volume_ok).fillna(False)
    exits = exit_bar.fillna(False)

    return entries, exits