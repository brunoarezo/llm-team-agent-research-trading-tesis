import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "exp_mult": (1.0, 4.0, "float"),
    "ma_n": (10, 100, "int"),
    "band_k": (1.0, 4.0, "float"),
    "hold_bars": (3, 40, "int"),
}


def indicators(df, atr_n, exp_mult, ma_n, band_k, hold_bars):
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

    # ATR calculado con las atr_n barras PREVIAS (shift(1)) para no mezclar
    # el true range de la barra actual con su propio umbral de comparación.
    atr = tr.rolling(atr_n, min_periods=atr_n).mean().shift(1)

    sma = close.rolling(ma_n, min_periods=ma_n).mean()
    band_lower = sma - band_k * atr

    expansion = tr > (exp_mult * atr)
    extreme_low = close < band_lower

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr"] = atr
    out["sma"] = sma
    out["band_lower"] = band_lower
    out["expansion"] = expansion
    out["extreme_low"] = extreme_low
    return out


def generate_signals(df, atr_n, exp_mult, ma_n, band_k, hold_bars):
    ind = indicators(df, atr_n, exp_mult, ma_n, band_k, hold_bars)

    close = df["close"].to_numpy()
    sma = ind["sma"].to_numpy()
    entry_raw = (ind["expansion"] & ind["extreme_low"]).to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_pos = 0

    for i in range(n):
        if not in_position:
            if entry_raw[i] and not np.isnan(sma[i]):
                entries[i] = True
                in_position = True
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            early_exit = (not np.isnan(sma[i])) and (close[i] > sma[i])
            time_exit = bars_in_pos >= hold_bars
            if early_exit or time_exit:
                exits[i] = True
                in_position = False

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits