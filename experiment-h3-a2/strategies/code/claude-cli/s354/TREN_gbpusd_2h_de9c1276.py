import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (15, 60, "int"),
    "vol_window": (30, 120, "int"),
    "ma_tendencia": (50, 150, "int"),
    "ma_salida": (10, 40, "int"),
    "hold_max": (10, 60, "int"),
}


def indicators(df, lookback, vol_window, ma_tendencia, ma_salida, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    donchian_high = close.shift(1).rolling(lookback).max()

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr14 = tr.rolling(14).mean()
    atr_median = atr14.rolling(vol_window).median()

    ma_tend = close.rolling(ma_tendencia).mean()
    ma_exit = close.rolling(ma_salida).mean()

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["atr14"] = atr14
    out["atr_median"] = atr_median
    out["ma_tendencia"] = ma_tend
    out["ma_salida"] = ma_exit
    return out


def generate_signals(df, lookback, vol_window, ma_tendencia, ma_salida, hold_max):
    ind = indicators(df, lookback, vol_window, ma_tendencia, ma_salida, hold_max)
    close = df["close"]

    breakout = close > ind["donchian_high"]
    vol_contenida = ind["atr14"] < ind["atr_median"]
    sobre_tendencia = close > ind["ma_tendencia"]

    entries_raw = (breakout & vol_contenida & sobre_tendencia).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0
    exit_ma = ind["ma_salida"].values
    close_vals = close.values
    entries_raw_vals = entries_raw.values

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            salida_ma = (
                not np.isnan(exit_ma[i]) and close_vals[i] < exit_ma[i]
            )
            salida_tiempo = bars_in_trade >= hold_max
            if salida_ma or salida_tiempo:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0
        else:
            if entries_raw_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_trade = 0

    return entries, exits