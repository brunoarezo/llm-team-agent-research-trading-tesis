import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback_signo": (20, 200, "int"),
    "frac_min": (0.50, 0.65, "float"),
    "sma_len": (80, 500, "int"),
    "frac_salida": (0.35, 0.52, "float"),
}


def indicators(df, lookback_signo, frac_min, sma_len, frac_salida):
    close = df["close"]

    up_bar = (close > close.shift(1)).astype(float)

    frac_up = up_bar.rolling(lookback_signo, min_periods=lookback_signo).mean()

    sma = close.rolling(sma_len, min_periods=sma_len).mean()

    out = pd.DataFrame(index=df.index)
    out["frac_up"] = frac_up
    out["sma"] = sma
    out["close_above_sma"] = close > sma
    return out


def generate_signals(df, lookback_signo, frac_min, sma_len, frac_salida):
    ind = indicators(df, lookback_signo, frac_min, sma_len, frac_salida)

    frac_up = ind["frac_up"]
    close_above_sma = ind["close_above_sma"]

    entries = (frac_up > frac_min) & close_above_sma
    exits = (frac_up < frac_salida) | (~close_above_sma)

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits