import pandas as pd
import numpy as np

PARAM_SPACE = {
    "sma_len": (20, 250, "int"),
    "n_window": (5, 60, "int"),
    "k_frac": (0.4, 0.95, "float"),
    "exit_confirm": (1, 6, "int"),
}


def indicators(df, sma_len, n_window, k_frac, exit_confirm):
    close = df["close"]

    sma = close.rolling(sma_len).mean()
    above = (close > sma).astype(float)
    frac_above = above.rolling(n_window).mean()

    below = (close < sma).astype(int)
    consec_below = below.groupby((below == 0).cumsum()).cumsum()

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["frac_above"] = frac_above
    out["consec_below"] = consec_below
    return out


def generate_signals(df, sma_len, n_window, k_frac, exit_confirm):
    close = df["close"]
    ind = indicators(df, sma_len, n_window, k_frac, exit_confirm)

    entries = (close > ind["sma"]) & (ind["frac_above"] >= k_frac)
    exits = ind["consec_below"] >= exit_confirm

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits