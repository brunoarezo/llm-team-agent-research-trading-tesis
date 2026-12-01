import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_bb": (10, 60, "int"),
    "k_bb": (1.0, 3.5, "float"),
    "n_persist": (1, 5, "int"),
    "techo_vol": (0.005, 0.05, "float"),
}


def indicators(df, n_bb, k_bb, n_persist, techo_vol):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma = close.rolling(n_bb, min_periods=n_bb).mean()
    std = close.rolling(n_bb, min_periods=n_bb).std(ddof=0)
    lower_band = sma - k_bb * std

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(n_bb, min_periods=n_bb).mean()
    atr_ratio = atr / close

    below_band = close < lower_band
    # racha de cierres consecutivos por debajo de la banda inferior, causal
    group = (~below_band).cumsum()
    consecutive_below = below_band.groupby(group).cumcount() + 1
    consecutive_below = consecutive_below.where(below_band, 0)

    # minimo de las n_bb barras PREVIAS a la barra actual (excluye la actual)
    min_prev = low.rolling(n_bb, min_periods=n_bb).min().shift(1)

    out = pd.DataFrame(
        {
            "sma": sma,
            "std": std,
            "lower_band": lower_band,
            "atr": atr,
            "atr_ratio": atr_ratio,
            "below_band": below_band,
            "consecutive_below": consecutive_below,
            "min_prev": min_prev,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_bb, k_bb, n_persist, techo_vol):
    ind = indicators(df, n_bb, k_bb, n_persist, techo_vol)

    close = df["close"]

    persist_ok = ind["consecutive_below"] >= n_persist
    vol_ok = ind["atr_ratio"] < techo_vol

    entries = ind["below_band"] & persist_ok & vol_ok
    entries = entries.fillna(False)

    exit_reversion = close > ind["sma"]
    exit_invalidacion = close < ind["min_prev"]

    exits = (exit_reversion | exit_invalidacion).fillna(False)

    return entries, exits