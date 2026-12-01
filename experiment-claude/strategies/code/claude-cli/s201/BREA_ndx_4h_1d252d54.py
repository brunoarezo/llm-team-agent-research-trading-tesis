import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (50, 200, "int"),
    "pers_n": (10, 60, "int"),
    "pers_thr": (0.60, 0.95, "float"),
    "pend_n": (5, 30, "int"),
}


def indicators(df, ma_n, pers_n, pers_thr, pend_n):
    close = df["close"]

    ma = close.rolling(ma_n, min_periods=ma_n).mean()

    above = (close > ma).astype(float)
    # fracción de las últimas pers_n barras cerradas por encima de la media
    frac = above.rolling(pers_n, min_periods=pers_n).mean()

    # pendiente de la media sobre pend_n barras (causal, sin datos futuros)
    ma_slope = ma - ma.shift(pend_n)

    exit_thr = pers_thr - 0.25

    out = pd.DataFrame(
        {
            "ma": ma,
            "above": above,
            "frac": frac,
            "ma_slope": ma_slope,
            "entry_thr": pd.Series(pers_thr, index=df.index),
            "exit_thr": pd.Series(exit_thr, index=df.index),
        },
        index=df.index,
    )
    return out


def generate_signals(df, ma_n, pers_n, pers_thr, pend_n):
    ind = indicators(df, ma_n, pers_n, pers_thr, pend_n)

    frac = ind["frac"]
    ma = ind["ma"]
    ma_slope = ind["ma_slope"]
    close = df["close"]

    exit_thr = pers_thr - 0.25

    frac_prev = frac.shift(1)

    valid = frac.notna() & frac_prev.notna() & ma_slope.notna() & ma.notna()

    # Entrada: la fracción de persistencia cruza al alza el umbral y la
    # media tiene pendiente positiva.
    cross_up = (frac_prev < pers_thr) & (frac >= pers_thr)
    entries = (cross_up & (ma_slope > 0) & valid).fillna(False)

    # Salida: la fracción de persistencia cae por debajo del umbral de
    # salida, o el cierre perfora la media, lo que ocurra antes.
    lost_persistence = frac < exit_thr
    lost_structure = close < ma
    exits = ((lost_persistence | lost_structure) & valid).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits