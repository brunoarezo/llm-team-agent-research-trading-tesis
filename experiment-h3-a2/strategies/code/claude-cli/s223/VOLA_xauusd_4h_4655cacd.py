import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (7, 28, "int"),
    "contr_pct": (10.0, 35.0, "float"),
    "sma_n": (10, 60, "int"),
    "neutral_band": (0.3, 2.0, "float"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, atr_n, contr_pct, sma_n, neutral_band, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    # Percentil rolling del ATR sobre las últimas 250 lecturas (solo pasado)
    atr_percentile_rank = atr.rolling(250, min_periods=atr_n).apply(
        lambda x: 100.0 * (x < x[-1]).sum() / len(x), raw=True
    )
    atr_median_250 = atr.rolling(250, min_periods=atr_n).median()

    sma = close.rolling(sma_n, min_periods=sma_n).mean()
    std = close.rolling(sma_n, min_periods=sma_n).std()
    dist_z = (close - sma) / std.replace(0, np.nan)

    out = pd.DataFrame(
        {
            "atr": atr,
            "atr_percentile_rank": atr_percentile_rank,
            "atr_median_250": atr_median_250,
            "sma": sma,
            "dist_z": dist_z,
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_n, contr_pct, sma_n, neutral_band, hold_max):
    ind = indicators(df, atr_n, contr_pct, sma_n, neutral_band, hold_max)

    atr = ind["atr"]
    pct_rank = ind["atr_percentile_rank"]
    dist_z = ind["dist_z"]
    atr_median = ind["atr_median_250"]

    contraction = pct_rank < contr_pct
    neutral_structure = dist_z.abs() < neutral_band

    entries = (contraction & neutral_structure).fillna(False)

    # Salida por normalización de volatilidad: ATR vuelve por encima de su mediana de 250 barras
    vol_normalized = (atr > atr_median).fillna(False)

    # Salida por tiempo máximo en la posición, contado desde cada entrada
    n = len(df)
    exits = pd.Series(False, index=df.index)
    in_position = False
    bars_in_trade = 0

    entries_arr = entries.to_numpy()
    vol_norm_arr = vol_normalized.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            if vol_norm_arr[i] or bars_in_trade >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0
        if not in_position and entries_arr[i] and not exits_arr[i]:
            in_position = True
            bars_in_trade = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits