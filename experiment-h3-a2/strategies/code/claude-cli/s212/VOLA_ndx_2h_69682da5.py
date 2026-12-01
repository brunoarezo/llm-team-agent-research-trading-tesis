import pandas as pd
import numpy as np

PARAM_SPACE = {
    "sma_long": (20, 250, "int"),
    "vol_mult": (1.0, 3.0, "float"),
    "atr_n": (5, 30, "int"),
    "hold_max": (3, 30, "int"),
}


def indicators(df, sma_long, vol_mult, atr_n, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    open_ = df["open"]

    # Media larga para el filtro de tendencia (usa solo cierres hasta la barra actual)
    sma = close.rolling(window=sma_long, min_periods=sma_long).mean()

    # Rango verdadero (true range) de cada barra
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    # ATR calculada con las atr_n barras hasta la barra ANTERIOR (sin la actual)
    atr_prev = tr.rolling(window=atr_n, min_periods=atr_n).mean().shift(1)

    out = pd.DataFrame(index=df.index)
    out["sma_long"] = sma
    out["true_range"] = tr
    out["atr_prev"] = atr_prev
    out["close_minus_sma"] = close - sma
    out["tr_over_atr"] = tr / atr_prev
    out["bar_return"] = close - open_
    out["vol_mult_atr"] = vol_mult * atr_prev

    return out


def generate_signals(df, sma_long, vol_mult, atr_n, hold_max):
    ind = indicators(df, sma_long, vol_mult, atr_n, hold_max)

    close = df["close"].to_numpy()
    high = df["high"].to_numpy()
    open_ = df["open"].to_numpy()

    sma = ind["sma_long"].to_numpy()
    tr = ind["true_range"].to_numpy()
    atr_prev = ind["atr_prev"].to_numpy()

    n = len(df)

    # Condiciones de señal (todas calculadas sobre datos ya cerrados de la barra t)
    trend_up = close > sma
    bearish = close < open_
    range_expansion = tr > (vol_mult * atr_prev)

    # np.nan en comparaciones ya produce False, pero forzamos con nan_to_num
    # para evitar cualquier ambigüedad de dtype.
    trend_up = np.where(np.isnan(sma), False, trend_up)
    range_expansion = np.where(np.isnan(atr_prev) | np.isnan(tr), False, range_expansion)

    signal = trend_up & bearish & range_expansion

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    signal_bar_high = 0.0
    bars_in_pos = 0

    for i in range(n):
        if in_position:
            bars_in_pos += 1
            if close[i] > signal_bar_high or bars_in_pos >= hold_max:
                exits[i] = True
                in_position = False
                signal_bar_high = 0.0
                bars_in_pos = 0
        else:
            if i > 0 and bool(signal[i - 1]):
                entries[i] = True
                in_position = True
                signal_bar_high = high[i - 1]
                bars_in_pos = 0

    entries = pd.Series(entries, index=df.index, dtype=bool)
    exits = pd.Series(exits, index=df.index, dtype=bool)

    return entries, exits