import pandas as pd
import numpy as np

PARAM_SPACE = {
    "fast_len": (3, 25, "int"),
    "slow_len": (20, 150, "int"),
    "vol_window": (30, 170, "int"),
    "band": (0.1, 1.5, "float"),
}


def indicators(df_a, df_b, fast_len, slow_len, vol_window, band):
    idx = df_a.index.intersection(df_b.index)
    a = df_a.loc[idx, "close"]
    b = df_b.loc[idx, "close"]

    a_norm = a / a.iloc[0]
    b_norm = b / b.iloc[0]
    ratio = a_norm / b_norm

    fast_ma = ratio.rolling(fast_len).mean()
    slow_ma = ratio.rolling(slow_len).mean()
    diff = fast_ma - slow_ma
    std_ratio = ratio.rolling(vol_window).std()
    threshold = band * std_ratio

    out = pd.DataFrame({
        "ratio": ratio,
        "fast_ma": fast_ma,
        "slow_ma": slow_ma,
        "diff": diff,
        "std_ratio": std_ratio,
        "threshold": threshold,
    }, index=idx)
    return out


def generate_signals(df_a, df_b, fast_len, slow_len, vol_window, band):
    ind = indicators(df_a, df_b, fast_len, slow_len, vol_window, band)

    fast_ma = ind["fast_ma"]
    slow_ma = ind["slow_ma"]
    diff = ind["diff"]
    threshold = ind["threshold"]

    long_condition = ((fast_ma > slow_ma) & (diff > threshold)).fillna(False)
    short_condition = ((fast_ma < slow_ma) & (diff < -threshold)).fillna(False)

    idx = ind.index
    n = len(idx)
    lc = long_condition.to_numpy()
    sc = short_condition.to_numpy()

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    pos = 0
    for i in range(n):
        if lc[i] and pos != 1:
            if pos == -1:
                salidas_corto[i] = True
                pos = 0
            else:
                entradas_largo[i] = True
                pos = 1
        elif sc[i] and pos != -1:
            if pos == 1:
                salidas_largo[i] = True
                pos = 0
            else:
                entradas_corto[i] = True
                pos = -1
        elif not lc[i] and not sc[i]:
            if pos == 1:
                salidas_largo[i] = True
                pos = 0
            elif pos == -1:
                salidas_corto[i] = True
                pos = 0

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto