import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (10, 60, "int"),
    "k_banda": (0.5, 3.0, "float"),
    "n_ventana": (5, 30, "int"),
    "frac_persistencia": (0.5, 0.95, "float"),
}


def indicators(df, ma_n, k_banda, n_ventana, frac_persistencia):
    close = df["close"]

    ma = close.rolling(ma_n).mean()
    ret = close.pct_change()
    vol = ret.rolling(ma_n).std()

    banda_sup = ma + k_banda * vol * ma

    sobre_banda = (close > banda_sup).astype(float)
    frac_sobre = sobre_banda.rolling(n_ventana).mean()

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["vol"] = vol
    out["banda_sup"] = banda_sup
    out["sobre_banda"] = sobre_banda
    out["frac_sobre"] = frac_sobre

    return out


def generate_signals(df, ma_n, k_banda, n_ventana, frac_persistencia):
    ind = indicators(df, ma_n, k_banda, n_ventana, frac_persistencia)

    frac_sobre = ind["frac_sobre"]
    sobre_banda = ind["sobre_banda"].astype(bool)
    close = df["close"]
    ma = ind["ma"]

    entries = (frac_sobre >= frac_persistencia) & sobre_banda
    exits = (close < ma) | (frac_sobre < 0.5)

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits