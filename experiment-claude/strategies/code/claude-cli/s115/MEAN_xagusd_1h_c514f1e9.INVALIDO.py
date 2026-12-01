import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_bajistas": (2, 8, "int"),
    "atr_n": (5, 30, "int"),
    "r_frac": (0.2, 1.5, "float"),
    "ma_n": (10, 60, "int"),
    "hold_max": (3, 30, "int"),
}


def indicators(df, n_bajistas, atr_n, r_frac, ma_n, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    # Rango de cada barra
    rng = high - low

    # True range / ATR (solo con datos hasta la barra actual)
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    # Media móvil de cierre
    ma = close.rolling(ma_n, min_periods=ma_n).mean()

    # Bandera de barra bajista (cierre por debajo de apertura)
    bearish = (close < open_).astype(float)
    bearish_count = bearish.rolling(n_bajistas, min_periods=n_bajistas).sum()

    # Secuencia de rangos estrictamente decrecientes: rng[t] < rng[t-1] para
    # cada uno de los últimos (n_bajistas - 1) pasos dentro de la ventana.
    rng_diff = rng.diff()
    decreasing_step = (rng_diff < 0).astype(float)
    win = max(n_bajistas - 1, 1)
    decreasing_count = decreasing_step.rolling(win, min_periods=win).sum()

    # Ratio de agotamiento: rango de la última barra vs ATR
    exhaustion_ratio = rng / atr

    # Máximo alto de la secuencia de n_bajistas barras (referencia de salida)
    seq_high = high.rolling(n_bajistas, min_periods=n_bajistas).max()

    out = pd.DataFrame(
        {
            "range": rng,
            "atr": atr,
            "ma": ma,
            "bearish_count": bearish_count,
            "decreasing_count": decreasing_count,
            "exhaustion_ratio": exhaustion_ratio,
            "seq_high": seq_high,
            "close_minus_ma": close - ma,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_bajistas, atr_n, r_frac, ma_n, hold_max):
    ind = indicators(df, n_bajistas, atr_n, r_frac, ma_n, hold_max)

    close = df["close"]
    high = df["high"]

    win = max(n_bajistas - 1, 1)

    cond_bearish = ind["bearish_count"] >= n_bajistas
    cond_decreasing = ind["decreasing_count"] >= win
    cond_exhaustion = ind["range"] < (r_frac * ind["atr"])
    cond_below_ma = close < ind["ma"]

    entry_raw = (
        cond_bearish
        & cond_decreasing
        & cond_exhaustion
        & cond_below_ma
    ).fillna(False)

    seq_high = ind["seq_high"]

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    entry_raw_arr = entry_raw.to_numpy()
    seq_high_arr = seq_high.to_numpy()
    close_arr = close.to_numpy()

    in_position = False
    ref_high = np.nan
    bars_since_entry = 0

    for t in range(n):
        if not in_position:
            if entry_raw_arr[t] and not np.isnan(seq_high_arr[t]):
                in_position = True
                ref_high = seq_high_arr[t]
                bars_since_entry = 0
                entries[t] = True
        else:
            bars_since_entry += 1
            if close_arr[t] > ref_high or bars_since_entry >= hold_max:
                exits[t] = True
                in_position = False

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits