import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_atr": (5, 30, "int"),
    "rango_mult": (1.0, 3.0, "float"),
    "fraccion_recuperacion": (0.2, 0.8, "float"),
    "hold_bars": (2, 20, "int"),
}


def indicators(df, ventana_atr, rango_mult, fraccion_recuperacion, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=ventana_atr, min_periods=ventana_atr).mean()

    bar_range = high - low
    rango_umbral = rango_mult * atr
    recuperacion = np.where(
        bar_range > 0, (close - low) / bar_range.replace(0, np.nan), np.nan
    )
    recuperacion = pd.Series(recuperacion, index=df.index)
    midpoint = (high + low) / 2.0

    out = pd.DataFrame(
        {
            "atr": atr,
            "bar_range": bar_range,
            "rango_umbral": rango_umbral,
            "recuperacion": recuperacion,
            "midpoint": midpoint,
            "fraccion_recuperacion": fraccion_recuperacion,
            "hold_bars": hold_bars,
        },
        index=df.index,
    )
    return out


def generate_signals(df, ventana_atr, rango_mult, fraccion_recuperacion, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    ind = indicators(df, ventana_atr, rango_mult, fraccion_recuperacion, hold_bars)
    atr = ind["atr"]
    bar_range = ind["bar_range"]
    rango_umbral = ind["rango_umbral"]
    recuperacion = ind["recuperacion"]
    midpoint = ind["midpoint"]

    rango_expandido = bar_range > rango_umbral
    bajista = close < open_
    cierre_recuperado = recuperacion >= fraccion_recuperacion

    condicion = rango_expandido & bajista & cierre_recuperado
    condicion = condicion.fillna(False)

    entries = condicion.copy()

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_vals = close.to_numpy()
    midpoint_vals = midpoint.to_numpy()

    for i in entry_idx:
        signal_mid = midpoint_vals[i]
        max_exit = min(i + hold_bars, n - 1)
        exit_pos = max_exit
        for j in range(i + 1, max_exit + 1):
            if close_vals[j] > signal_mid:
                exit_pos = j
                break
        exits.iloc[exit_pos] = True

    return entries, exits