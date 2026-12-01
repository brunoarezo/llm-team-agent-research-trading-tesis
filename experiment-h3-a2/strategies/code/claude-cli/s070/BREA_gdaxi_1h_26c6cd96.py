import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_entry": (10, 60, "int"),
    "n_trend": (20, 100, "int"),
    "n_exit": (5, 40, "int"),
    "vol_lookback": (50, 200, "int"),
    "max_hold": (10, 80, "int"),
}


def indicators(df, n_entry, n_trend, n_exit, vol_lookback, max_hold):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Canal Donchian superior (máximo de n_entry barras cerradas, desplazado 1)
    donchian_high = high.rolling(window=n_entry, min_periods=n_entry).max().shift(1)

    # Canal Donchian inferior para la salida (mínimo de n_exit barras cerradas, desplazado 1)
    donchian_low = low.rolling(window=n_exit, min_periods=n_exit).min().shift(1)

    # Media móvil de tendencia de medio plazo
    trend_sma = close.rolling(window=n_trend, min_periods=n_trend).mean()

    # True range y su media (ATR simple) de 14 barras
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr14 = tr.rolling(window=14, min_periods=14).mean()

    # Mediana móvil del ATR sobre vol_lookback barras (solo pasado, sin centrar)
    atr_median = atr14.rolling(window=vol_lookback, min_periods=vol_lookback).median()

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["donchian_low"] = donchian_low
    out["trend_sma"] = trend_sma
    out["atr14"] = atr14
    out["atr_median"] = atr_median
    return out


def generate_signals(df, n_entry, n_trend, n_exit, vol_lookback, max_hold):
    ind = indicators(df, n_entry, n_trend, n_exit, vol_lookback, max_hold)
    close = df["close"]

    donchian_high = ind["donchian_high"]
    donchian_low = ind["donchian_low"]
    trend_sma = ind["trend_sma"]
    atr14 = ind["atr14"]
    atr_median = ind["atr_median"]

    prev_close = close.shift(1)

    breakout_up = (close > donchian_high) & (prev_close <= donchian_high.shift(1))
    trend_filter = close > trend_sma
    vol_filter = atr14 > atr_median

    entries = breakout_up & trend_filter & vol_filter
    entries = entries.fillna(False)

    breakdown = (close < donchian_low) & (prev_close >= donchian_low.shift(1))
    exits_channel = breakdown.fillna(False)

    # Salida por tiempo máximo en posición, calculada a partir de las entradas
    # sin usar información futura: se cuenta cuántas barras han pasado desde
    # la última entrada activa.
    n = len(df)
    bars_since_entry = np.full(n, np.nan)
    last_entry_idx = -1
    entries_arr = entries.to_numpy()
    for i in range(n):
        if entries_arr[i]:
            last_entry_idx = i
        if last_entry_idx >= 0:
            bars_since_entry[i] = i - last_entry_idx

    time_exit = pd.Series(bars_since_entry >= max_hold, index=df.index).fillna(False)

    exits = (exits_channel | time_exit).fillna(False)

    return entries, exits