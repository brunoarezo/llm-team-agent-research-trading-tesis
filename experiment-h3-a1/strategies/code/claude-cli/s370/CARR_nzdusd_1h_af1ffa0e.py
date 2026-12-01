import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_canal": (10, 60, "int"),
    "n_vol": (5, 30, "int"),
    "vol_lookback": (100, 300, "int"),
    "hold_max": (10, 100, "int"),
}


def indicators(df, n_canal, n_vol, vol_lookback, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    donchian_high = high.rolling(n_canal).max()
    donchian_low = low.rolling(n_canal).min()
    canal_rango = donchian_high - donchian_low

    cuartil_bajo = donchian_low + 0.25 * canal_rango
    cuartil_alto = donchian_low + 0.75 * canal_rango

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(n_vol).mean()
    atr_mediana = atr.rolling(vol_lookback).median()

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["donchian_low"] = donchian_low
    out["cuartil_bajo"] = cuartil_bajo
    out["cuartil_alto"] = cuartil_alto
    out["atr"] = atr
    out["atr_mediana"] = atr_mediana
    out["close"] = close
    return out


def generate_signals(df, n_canal, n_vol, vol_lookback, hold_max):
    ind = indicators(df, n_canal, n_vol, vol_lookback, hold_max)
    close = df["close"]

    banda_baja = close <= ind["cuartil_bajo"]
    vol_comprimida = ind["atr"] < ind["atr_mediana"]
    no_rompe_estructura = close > ind["donchian_low"]

    entries = banda_baja & vol_comprimida & no_rompe_estructura
    entries = entries.fillna(False)

    toca_banda_alta = close >= ind["cuartil_alto"]
    rompe_minimo = close < ind["donchian_low"]

    exits_signal = (toca_banda_alta | rompe_minimo).fillna(False)

    entries_arr = entries.to_numpy()
    exits_signal_arr = exits_signal.to_numpy()
    n = len(df)

    final_entries = np.zeros(n, dtype=bool)
    final_exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_trade = 0

    for i in range(n):
        if not in_position:
            if entries_arr[i]:
                final_entries[i] = True
                in_position = True
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            if exits_signal_arr[i] or bars_in_trade >= hold_max:
                final_exits[i] = True
                in_position = False
                bars_in_trade = 0

    entries_out = pd.Series(final_entries, index=df.index)
    exits_out = pd.Series(final_exits, index=df.index)

    return entries_out, exits_out