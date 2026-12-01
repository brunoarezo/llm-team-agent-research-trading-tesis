import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 150, "int"),
    "k_entrada": (1.0, 3.0, "float"),
    "mult_vol": (0.5, 1.2, "float"),
    "hold_max": (4, 30, "int"),
}


def indicators(df, ventana, k_entrada, mult_vol, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    m = close.rolling(window=ventana, min_periods=ventana).mean()
    s = close.rolling(window=ventana, min_periods=ventana).std()

    banda_inferior = m - k_entrada * s

    vol_mean_3 = volume.rolling(window=3, min_periods=3).mean()
    vol_median_50 = volume.rolling(window=50, min_periods=50).median()
    vol_ratio = vol_mean_3 / vol_median_50

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    tr_mean_3 = tr.rolling(window=3, min_periods=3).mean()
    tr_median_50 = tr.rolling(window=50, min_periods=50).median()
    tr_ratio = tr_mean_3 / tr_median_50

    out = pd.DataFrame(index=df.index)
    out["m"] = m
    out["s"] = s
    out["banda_inferior"] = banda_inferior
    out["vol_mean_3"] = vol_mean_3
    out["vol_median_50"] = vol_median_50
    out["vol_ratio"] = vol_ratio
    out["tr"] = tr
    out["tr_mean_3"] = tr_mean_3
    out["tr_median_50"] = tr_median_50
    out["tr_ratio"] = tr_ratio

    return out


def generate_signals(df, ventana, k_entrada, mult_vol, hold_max):
    close = df["close"]
    ind = indicators(df, ventana, k_entrada, mult_vol, hold_max)

    m = ind["m"]
    banda_inferior = ind["banda_inferior"]
    vol_ratio = ind["vol_ratio"]
    tr_ratio = ind["tr_ratio"]

    cond_valid = (
        m.notna()
        & banda_inferior.notna()
        & vol_ratio.notna()
        & tr_ratio.notna()
    )

    cond_sobreventa = close <= banda_inferior
    cond_sin_participacion = vol_ratio < mult_vol
    cond_sin_expansion = tr_ratio <= 1.5

    entry_signal = (
        cond_valid
        & cond_sobreventa
        & cond_sin_participacion
        & cond_sin_expansion
    )

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1

    close_vals = close.values
    m_vals = m.values
    entry_vals = entry_signal.values

    for i in range(n):
        if not in_position:
            if entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
        else:
            reached_mean = (
                not np.isnan(m_vals[i]) and close_vals[i] >= m_vals[i]
            )
            held_too_long = (i - entry_idx) >= hold_max

            if reached_mean or held_too_long:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1

    return entries, exits