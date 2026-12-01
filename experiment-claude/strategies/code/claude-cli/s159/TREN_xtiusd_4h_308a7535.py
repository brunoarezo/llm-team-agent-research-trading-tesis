import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (15, 45, "int"),
    "vol_mult": (1.0, 2.5, "float"),
    "tendencia_n": (30, 120, "int"),
    "salida_n": (5, 20, "int"),
    "stop_atr": (1.5, 5.0, "float"),
}


def indicators(df, donchian_n, vol_mult, tendencia_n, salida_n, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    donchian_high_prev = high.rolling(donchian_n).max().shift(1)
    donchian_low_exit_prev = low.rolling(salida_n).min().shift(1)

    vol_avg20 = volume.rolling(20).mean()
    vol_ratio = volume / vol_avg20

    sma_tendencia = close.rolling(tendencia_n).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(14).mean()

    out = pd.DataFrame(index=df.index)
    out["donchian_high_prev"] = donchian_high_prev
    out["donchian_low_exit_prev"] = donchian_low_exit_prev
    out["vol_avg20"] = vol_avg20
    out["vol_ratio"] = vol_ratio
    out["sma_tendencia"] = sma_tendencia
    out["atr14"] = atr14
    out["close"] = close

    return out


def generate_signals(df, donchian_n, vol_mult, tendencia_n, salida_n, stop_atr):
    ind = indicators(df, donchian_n, vol_mult, tendencia_n, salida_n, stop_atr)

    close = df["close"]

    breakout = close > ind["donchian_high_prev"]
    vol_expansion = ind["vol_ratio"] > vol_mult
    trend_filter = close > ind["sma_tendencia"]

    entries = breakout & vol_expansion & trend_filter
    entries = entries.fillna(False)

    donchian_exit = close < ind["donchian_low_exit_prev"]

    entry_price = close.where(entries).ffill()
    atr_at_entry = ind["atr14"].where(entries).ffill()
    stop_level = entry_price - stop_atr * atr_at_entry
    stop_hit = close < stop_level

    exits = (donchian_exit | stop_hit).fillna(False)

    return entries, exits