import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (10, 60, "int"),
    "vol_n": (10, 60, "int"),
    "mult_vol": (1.0, 3.0, "float"),
    "salida_n": (5, 40, "int"),
    "stop_atr": (1.0, 5.0, "float"),
}


def indicators(df, donchian_n, vol_n, mult_vol, salida_n, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    donchian_high_prev = high.rolling(donchian_n).max().shift(1)
    donchian_low_exit_prev = low.rolling(salida_n).min().shift(1)

    vol_ma_prev = volume.rolling(vol_n).mean().shift(1)
    vol_ratio = volume / vol_ma_prev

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
    out["vol_ma_prev"] = vol_ma_prev
    out["vol_ratio"] = vol_ratio
    out["atr14"] = atr14
    out["vol_threshold"] = mult_vol * vol_ma_prev
    out["stop_level_offset"] = stop_atr * atr14
    return out


def generate_signals(df, donchian_n, vol_n, mult_vol, salida_n, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    ind = indicators(df, donchian_n, vol_n, mult_vol, salida_n, stop_atr)

    breakout = close > ind["donchian_high_prev"]
    high_activity = volume > ind["vol_threshold"]

    entries = (breakout & high_activity).fillna(False)

    exit_low = close < ind["donchian_low_exit_prev"]
    exit_low = exit_low.fillna(False)

    entry_price = close.where(entries).ffill()
    stop_level = entry_price - ind["stop_level_offset"]
    exit_stop = (close < stop_level).fillna(False)

    exits = (exit_low | exit_stop).fillna(False)

    return entries, exits