import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "mult_atr": (1.0, 2.5, "float"),
    "band_n": (10, 50, "int"),
    "k_band": (0.5, 3.0, "float"),
    "hold_max": (5, 50, "int"),
}


def indicators(df, atr_n, mult_atr, band_n, k_band, hold_max):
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
    # mediana móvil de las últimas 200 barras del propio ATR (sin usar futuro)
    atr_median = atr.rolling(200, min_periods=50).median()
    vol_ratio = atr / atr_median

    band_ma = close.rolling(band_n, min_periods=band_n).mean()
    band_std = close.rolling(band_n, min_periods=band_n).std(ddof=0)
    band_lower = band_ma - k_band * band_std
    dist_to_lower = close - band_lower

    out = pd.DataFrame(
        {
            "atr": atr,
            "atr_median": atr_median,
            "vol_ratio": vol_ratio,
            "band_ma": band_ma,
            "band_std": band_std,
            "band_lower": band_lower,
            "dist_to_lower": dist_to_lower,
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_n, mult_atr, band_n, k_band, hold_max):
    ind = indicators(df, atr_n, mult_atr, band_n, k_band, hold_max)
    close = df["close"]

    vol_expansion = ind["vol_ratio"] > mult_atr
    below_band = close < ind["band_lower"]

    # señal calculada con la barra cerrada t; se ejecuta en la barra t+1
    raw_entry = (vol_expansion & below_band).fillna(False)
    entries = raw_entry.shift(1).fillna(False)

    above_ma = (close > ind["band_ma"]).fillna(False).to_numpy()
    entries_arr = entries.to_numpy()

    n = len(df)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_pos = 0
    for i in range(n):
        if not in_position:
            if entries_arr[i]:
                in_position = True
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            if above_ma[i] or bars_in_pos >= hold_max:
                exits_arr[i] = True
                in_position = False

    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits