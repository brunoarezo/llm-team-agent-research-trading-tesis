import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "exp_mult": (1.2, 3.0, "float"),
    "tendencia_n": (10, 60, "int"),
    "hold_max": (3, 30, "int"),
}


def indicators(df, atr_n, exp_mult, tendencia_n, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)

    atr = tr.rolling(atr_n, min_periods=atr_n).mean().shift(1)

    bar_range = high - low
    expansion_ratio = bar_range / atr

    close_pos = (close - low) / bar_range.replace(0, np.nan)

    trend_mean = close.rolling(tendencia_n, min_periods=tendencia_n).mean()

    out = pd.DataFrame({
        "atr": atr,
        "bar_range": bar_range,
        "expansion_ratio": expansion_ratio,
        "close_pos": close_pos,
        "trend_mean": trend_mean,
    }, index=df.index)

    return out


def generate_signals(df, atr_n, exp_mult, tendencia_n, hold_max):
    ind = indicators(df, atr_n, exp_mult, tendencia_n, hold_max)

    close = df["close"]

    expansion_extrema = ind["expansion_ratio"] > exp_mult
    cierre_tercio_superior = ind["close_pos"] > 0.66
    debajo_media = close < ind["trend_mean"]

    entries = expansion_extrema & cierre_tercio_superior & debajo_media
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_vals = close.to_numpy()
    trend_vals = ind["trend_mean"].to_numpy()

    for i in entry_idx:
        limit = min(i + hold_max, n - 1)
        exit_pos = None
        for j in range(i + 1, limit + 1):
            tm = trend_vals[j]
            if not np.isnan(tm) and close_vals[j] > tm:
                exit_pos = j
                break
        if exit_pos is None:
            exit_pos = limit
        exits.iloc[exit_pos] = True

    return entries, exits