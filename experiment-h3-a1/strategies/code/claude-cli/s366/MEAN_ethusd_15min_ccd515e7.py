import pandas as pd
import numpy as np

PARAM_SPACE = {
    "racha": (2, 6, "int"),
    "ma_corta": (5, 30, "int"),
    "ma_larga": (50, 150, "int"),
    "hold_max": (4, 40, "int"),
}


def indicators(df, racha, ma_corta, ma_larga, hold_max):
    close = df["close"]

    sma_corta = close.rolling(window=ma_corta, min_periods=ma_corta).mean()
    sma_larga = close.rolling(window=ma_larga, min_periods=ma_larga).mean()

    down_bar = close < close.shift(1)
    racha_down = down_bar.rolling(window=racha, min_periods=racha).sum() == racha

    below_corta = close < sma_corta
    above_larga = close > sma_larga

    out = pd.DataFrame(index=df.index)
    out["sma_corta"] = sma_corta
    out["sma_larga"] = sma_larga
    out["racha_down"] = racha_down.astype(float)
    out["below_corta"] = below_corta.astype(float)
    out["above_larga"] = above_larga.astype(float)

    return out


def generate_signals(df, racha, ma_corta, ma_larga, hold_max):
    close = df["close"]

    ind = indicators(df, racha, ma_corta, ma_larga, hold_max)

    sma_corta = ind["sma_corta"]
    racha_down = ind["racha_down"] == 1.0
    below_corta = ind["below_corta"] == 1.0
    above_larga = ind["above_larga"] == 1.0

    entry_cond = racha_down & below_corta & above_larga

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_pos = 0

    entry_valid = entry_cond.values
    close_vals = close.values
    sma_corta_vals = sma_corta.values

    for i in range(n):
        if not in_position:
            if entry_valid[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            cond_exit_ma = (
                not np.isnan(sma_corta_vals[i]) and close_vals[i] > sma_corta_vals[i]
            )
            cond_exit_hold = bars_in_pos >= hold_max
            if cond_exit_ma or cond_exit_hold:
                exits.iloc[i] = True
                in_position = False
                bars_in_pos = 0

    return entries, exits