import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_lookback": (12, 70, "int"),
    "trend_window": (100, 500, "int"),
    "atr_window": (20, 90, "int"),
    "trail_mult": (1.2, 4.0, "float"),
}


def indicators(df, entry_lookback, trend_window, atr_window, trail_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    # Techo de cierres de las barras anteriores (excluida la actual)
    ceiling = close.shift(1).rolling(entry_lookback).max()

    # Media larga de tendencia
    sma_trend = close.rolling(trend_window).mean()

    # True range y ATR (recalculado barra a barra; el "congelado" se hace en generate_signals)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_window).mean()

    out = pd.DataFrame(index=df.index)
    out["ceiling"] = ceiling
    out["sma_trend"] = sma_trend
    out["atr"] = atr
    out["trail_distance"] = atr * trail_mult
    return out


def generate_signals(df, entry_lookback, trend_window, atr_window, trail_mult):
    close = df["close"]
    ind = indicators(df, entry_lookback, trend_window, atr_window, trail_mult)

    ceiling = ind["ceiling"]
    sma_trend = ind["sma_trend"]
    atr = ind["atr"]

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_vals = close.to_numpy()
    ceiling_vals = ceiling.to_numpy()
    sma_vals = sma_trend.to_numpy()
    atr_vals = atr.to_numpy()

    in_position = False
    hh = np.nan          # máximo de cierres desde la entrada
    atr0 = np.nan         # ATR congelado en la barra de entrada

    for i in range(n):
        c = close_vals[i]

        if not in_position:
            cond_breakout = (not np.isnan(ceiling_vals[i])) and (c > ceiling_vals[i])
            cond_trend = (not np.isnan(sma_vals[i])) and (c > sma_vals[i])
            cond_atr_ok = not np.isnan(atr_vals[i])

            if cond_breakout and cond_trend and cond_atr_ok:
                entries[i] = True
                in_position = True
                hh = c
                atr0 = atr_vals[i]  # se CONGELA aquí, no se recalcula mientras dure la posición
        else:
            if c > hh:
                hh = c

            stop_level = hh - trail_mult * atr0
            if c < stop_level:
                exits[i] = True
                in_position = False
                hh = np.nan
                atr0 = np.nan

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s