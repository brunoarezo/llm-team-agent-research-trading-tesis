import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "lookback": (20, 120, "int"),
    "percentil_compresion": (0.05, 0.5, "float"),
    "canal_n": (10, 60, "int"),
    "trail_mult": (1.0, 4.0, "float"),
}


def _atr(df, atr_n):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()
    return atr


def _rolling_percentile_rank(series, window):
    # Percentil causal: posicion (0-1) del valor de la barra actual dentro de
    # su propia ventana de las ultimas `window` observaciones (incluida ella
    # misma). No usa datos futuros: cada ventana termina en la barra actual.
    def pct_rank(x):
        last = x[-1]
        if np.isnan(last):
            return np.nan
        valid = x[~np.isnan(x)]
        if valid.size == 0:
            return np.nan
        return float((valid <= last).mean())

    return series.rolling(window=window, min_periods=window).apply(pct_rank, raw=True)


def indicators(df, atr_n, lookback, percentil_compresion, canal_n, trail_mult):
    high = df["high"]
    low = df["low"]

    atr = _atr(df, atr_n)
    atr_percentile = _rolling_percentile_rank(atr, lookback)

    # Canal de Donchian excluyendo la barra en curso (shift(1)).
    canal_alto = high.rolling(window=canal_n, min_periods=canal_n).max().shift(1)
    canal_bajo = low.rolling(window=canal_n, min_periods=canal_n).min().shift(1)

    compresion = (atr_percentile < percentil_compresion).astype(float)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_percentile"] = atr_percentile
    out["canal_alto"] = canal_alto
    out["canal_bajo"] = canal_bajo
    out["compresion"] = compresion
    out["trail_mult"] = trail_mult
    return out


def generate_signals(df, atr_n, lookback, percentil_compresion, canal_n, trail_mult):
    ind = indicators(df, atr_n, lookback, percentil_compresion, canal_n, trail_mult)

    close = df["close"].to_numpy()
    atr = ind["atr"].to_numpy()
    canal_alto = ind["canal_alto"].to_numpy()
    canal_bajo = ind["canal_bajo"].to_numpy()
    compresion = ind["compresion"].to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    max_since_entry = -np.inf

    for i in range(n):
        c = close[i]

        if in_position:
            if c > max_since_entry:
                max_since_entry = c

            atr_i = atr[i]
            trail_stop = (
                max_since_entry - trail_mult * atr_i if not np.isnan(atr_i) else -np.inf
            )
            cb = canal_bajo[i]
            hit_trail = c < trail_stop
            hit_canal = (not np.isnan(cb)) and (c < cb)

            if hit_trail or hit_canal:
                exits[i] = True
                in_position = False
                max_since_entry = -np.inf
        else:
            ca = canal_alto[i]
            comp = compresion[i]
            if (comp == 1.0) and (not np.isnan(ca)) and (c > ca):
                entries[i] = True
                in_position = True
                max_since_entry = c

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits