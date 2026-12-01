import numpy as np
import pandas as pd

PARAM_SPACE = {
    "gap_atr": (0.2, 1.2, "float"),
    "trend_n": (10, 100, "int"),
    "fill_frac": (0.2, 0.8, "float"),
    "hold_bars": (2, 10, "int"),
    "stop_atr": (0.5, 2.5, "float"),
}

_ATR_N = 14


def _base_series(df, trend_n):
    day = df.index.normalize()

    # ATR(14) causal: usa high/low/close hasta la barra actual.
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(_ATR_N, min_periods=_ATR_N).mean()
    # ATR "conocido" antes de que se forme el hueco de hoy: el de la barra previa.
    atr_prev = atr.shift(1)

    # Primera barra de cada sesión (día): la barra anterior pertenece a otro día.
    first_bar = day != day.shift(1)

    # Cierre de la sesión anterior, disponible en su totalidad antes de que
    # empiece la sesión actual (shift a nivel de día, no de barra: no hay fuga).
    daily_close = df.groupby(day)["close"].last()
    prev_day_close = daily_close.shift(1)
    prev_close_series = day.map(prev_day_close)

    # Open del día: el primer valor de cada grupo solo depende de esa misma
    # barra (o de barras anteriores), nunca del futuro.
    day_open = df.groupby(day)["open"].transform("first")

    # SMA de tendencia, causal.
    sma_trend = df["close"].rolling(trend_n, min_periods=trend_n).mean()

    # Tamaño del hueco bajista (positivo si el open quedó por debajo del
    # cierre previo).
    gap_size = prev_day_close.reindex(daily_close.index)
    gap_size = day.map(prev_day_close) - day_open

    bar_num = df.groupby(day).cumcount()

    return {
        "day": day,
        "atr": atr,
        "atr_prev": atr_prev,
        "first_bar": first_bar,
        "prev_close_series": prev_close_series,
        "day_open": day_open,
        "sma_trend": sma_trend,
        "gap_size": gap_size,
        "bar_num": bar_num,
    }


def indicators(df, gap_atr, trend_n, fill_frac, hold_bars, stop_atr):
    b = _base_series(df, trend_n)

    gap_threshold = gap_atr * b["atr_prev"]
    gap_down_material = (b["prev_close_series"] - b["day_open"]) > gap_threshold
    bullish_first_bar = df["close"] > df["open"]
    trend_ok = df["close"] > b["sma_trend"]

    raw_signal = (
        b["first_bar"] & gap_down_material & bullish_first_bar & trend_ok
    ).fillna(False)

    target_level = b["day_open"] + fill_frac * b["gap_size"]

    # Precio y ATR "de entrada": el open de la barra en que dispara la señal
    # (barra siguiente a la primera de sesión), propagados hacia adelante
    # solo dentro del mismo día (ffill = únicamente pasado).
    entry_open_raw = df["open"].where(raw_signal.shift(1, fill_value=False))
    entry_price = entry_open_raw.groupby(b["day"]).ffill()

    atr_signal_raw = b["atr_prev"].where(raw_signal)
    atr_at_signal = atr_signal_raw.groupby(b["day"]).ffill()

    entry_bar_raw = b["bar_num"].where(raw_signal.shift(1, fill_value=False))
    entry_bar_num = entry_bar_raw.groupby(b["day"]).ffill()

    stop_level = entry_price - stop_atr * atr_at_signal

    out = pd.DataFrame(index=df.index)
    out["atr"] = b["atr"]
    out["atr_prev"] = b["atr_prev"]
    out["gap_threshold"] = gap_threshold
    out["gap_size"] = b["gap_size"]
    out["day_open"] = b["day_open"]
    out["prev_day_close"] = b["prev_close_series"]
    out["sma_trend"] = b["sma_trend"]
    out["raw_signal"] = raw_signal.astype(float)
    out["target_level"] = target_level
    out["entry_price"] = entry_price
    out["stop_level"] = stop_level
    out["bar_num"] = b["bar_num"].astype(float)
    out["entry_bar_num"] = entry_bar_num
    return out


def generate_signals(df, gap_atr, trend_n, fill_frac, hold_bars, stop_atr):
    b = _base_series(df, trend_n)

    gap_threshold = gap_atr * b["atr_prev"]
    gap_down_material = (b["prev_close_series"] - b["day_open"]) > gap_threshold
    bullish_first_bar = df["close"] > df["open"]
    trend_ok = df["close"] > b["sma_trend"]

    raw_signal = (
        b["first_bar"] & gap_down_material & bullish_first_bar & trend_ok
    ).fillna(False)

    # Entrada al abrir la barra siguiente a la primera barra de sesión.
    entries = raw_signal.shift(1, fill_value=False)

    target_level = b["day_open"] + fill_frac * b["gap_size"]

    entry_open_raw = df["open"].where(entries)
    entry_price = entry_open_raw.groupby(b["day"]).ffill()

    atr_signal_raw = b["atr_prev"].where(raw_signal)
    atr_at_signal = atr_signal_raw.groupby(b["day"]).ffill()

    entry_bar_raw = b["bar_num"].where(entries)
    entry_bar_num = entry_bar_raw.groupby(b["day"]).ffill()

    stop_level = entry_price - stop_atr * atr_at_signal

    exit_target = df["close"] >= target_level
    exit_hold = (b["bar_num"] - entry_bar_num) >= hold_bars
    exit_stop = df["low"] <= stop_level
    # Cierre de sesión: al no poder mirar la barra futura, se fuerza el
    # cierre de cualquier posición que siga viva en cuanto empieza el día
    # siguiente (equivalente causal a "cierre de sesión").
    exit_new_day = b["first_bar"]

    exits = (exit_target | exit_hold | exit_stop | exit_new_day).fillna(False)

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits