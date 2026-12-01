import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n": (10, 60, "int"),
    "comp_pct": (0.10, 0.50, "float"),
    "vol_mult": (1.0, 3.0, "float"),
    "atr_mult": (1.5, 5.0, "float"),
    "max_hold": (5, 60, "int"),
}


def indicators(df, n, comp_pct, vol_mult, atr_mult, max_hold):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]
    prev_close = close.shift(1)

    # Rango de compresion: amplitud de las ultimas n barras normalizada por precio
    rolling_high_n = high.rolling(n, min_periods=n).max()
    rolling_low_n = low.rolling(n, min_periods=n).min()
    range_ratio = (rolling_high_n - rolling_low_n) / close

    # Percentil movil del rango de compresion sobre las ultimas 250 barras
    range_percentile = range_ratio.rolling(250, min_periods=max(50, n)).quantile(comp_pct)

    # Nivel de ruptura: maximo de las n barras PREVIAS (no incluye la barra actual)
    breakout_level = high.rolling(n, min_periods=n).max().shift(1)

    # Volumen medio de las n barras previas y ratio de participacion de la barra actual
    vol_avg_prior = volume.rolling(n, min_periods=n).mean().shift(1)
    vol_ratio = volume / vol_avg_prior

    # ATR (rango verdadero medio) de n barras
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(n, min_periods=n).mean()

    out = pd.DataFrame(index=df.index)
    out["range_ratio"] = range_ratio
    out["range_percentile"] = range_percentile
    out["breakout_level"] = breakout_level
    out["vol_ratio"] = vol_ratio
    out["atr"] = atr
    return out


def generate_signals(df, n, comp_pct, vol_mult, atr_mult, max_hold):
    ind = indicators(df, n, comp_pct, vol_mult, atr_mult, max_hold)

    close = df["close"].values
    high = df["high"].values

    range_ratio = ind["range_ratio"].values
    range_percentile = ind["range_percentile"].values
    breakout_level = ind["breakout_level"].values
    vol_ratio = ind["vol_ratio"].values
    atr = ind["atr"].values

    n_bars = len(df)
    entries = np.zeros(n_bars, dtype=bool)
    exits = np.zeros(n_bars, dtype=bool)

    valid = (
        ~np.isnan(range_ratio)
        & ~np.isnan(range_percentile)
        & ~np.isnan(breakout_level)
        & ~np.isnan(vol_ratio)
    )
    raw_entry = (
        valid
        & (range_ratio < range_percentile)
        & (close > breakout_level)
        & (vol_ratio > vol_mult)
    )

    in_position = False
    entry_bar = -1
    running_max = -np.inf

    for i in range(n_bars):
        if in_position:
            if high[i] > running_max:
                running_max = high[i]
            stop_level = running_max - atr_mult * atr[i] if not np.isnan(atr[i]) else -np.inf
            bars_held = i - entry_bar
            if close[i] < stop_level or bars_held >= max_hold:
                exits[i] = True
                in_position = False
                entry_bar = -1
                running_max = -np.inf
                continue

        if not in_position and raw_entry[i]:
            entries[i] = True
            in_position = True
            entry_bar = i
            running_max = high[i]

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s