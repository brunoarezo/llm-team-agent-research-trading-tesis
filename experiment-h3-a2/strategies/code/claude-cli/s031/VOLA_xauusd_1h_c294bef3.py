import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_rango": (5, 30, "int"),
    "mult_rango": (1.0, 3.0, "float"),
    "close_frac": (0.2, 0.6, "float"),
    "vol_mult": (0.5, 1.2, "float"),
    "hold_n": (5, 40, "int"),
}


def indicators(df, n_rango, mult_rango, close_frac, vol_mult, hold_n):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    rango = high - low
    # media móvil del rango desplazada una barra: nunca usa la barra actual
    rango_med = rango.rolling(n_rango).mean().shift(1)
    vol_prev = volume.shift(1)

    close_pos = (close - low) / rango.replace(0.0, np.nan)
    mid_range = (high + low) / 2.0

    umbral_rango = mult_rango * rango_med
    umbral_vol = vol_mult * vol_prev
    umbral_close = low + close_frac * rango

    out = pd.DataFrame(
        {
            "rango": rango,
            "rango_med": rango_med,
            "vol_prev": vol_prev,
            "close_pos": close_pos,
            "mid_range": mid_range,
            "umbral_rango": umbral_rango,
            "umbral_vol": umbral_vol,
            "umbral_close": umbral_close,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_rango, mult_rango, close_frac, vol_mult, hold_n):
    ind = indicators(df, n_rango, mult_rango, close_frac, vol_mult, hold_n)

    high = df["high"].values
    low = df["low"].values
    close = df["close"].values

    rango = ind["rango"].values
    rango_med = ind["rango_med"].values
    umbral_vol = ind["umbral_vol"].values
    volume = df["volume"].values

    entry_cond = (
        (rango > mult_rango * rango_med)
        & (volume < umbral_vol)
        & (close < (low + close_frac * rango))
    )
    entry_cond = np.where(
        np.isnan(rango_med) | np.isnan(umbral_vol), False, entry_cond
    )

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_mid = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            if close[i] > entry_mid or bars_held >= hold_n:
                exits.iloc[i] = True
                in_position = False
        else:
            if entry_cond[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_mid = (high[i] + low[i]) / 2.0

    return entries, exits