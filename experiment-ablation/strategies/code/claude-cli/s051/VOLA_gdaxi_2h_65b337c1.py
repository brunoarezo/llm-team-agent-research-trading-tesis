import pandas as pd
import numpy as np


PARAM_SPACE = {
    "m": (5, 30, "int"),            # ventana corta para RV y volumen (barras de 2h)
    "long_mult": (3, 8, "int"),     # ventana larga = m * long_mult
    "c": (0.3, 0.9, "float"),       # umbral de compresion RV_corto/RV_largo para entrar
    "exit_mult": (0.8, 1.5, "float"),  # umbral de ruptura RV_corto/RV_largo para salir
    "max_hold": (10, 80, "int"),    # maximo de barras de 2h en posicion
}


def indicators(df, m, long_mult, c, exit_mult, max_hold):
    close = df["close"]
    volume = df["volume"]

    long_window = int(m * long_mult)

    returns = close.pct_change()

    rv_short = returns.rolling(window=m, min_periods=m).std()
    rv_long = returns.rolling(window=long_window, min_periods=long_window).std()
    rv_ratio = rv_short / rv_long

    vol_short_avg = volume.rolling(window=m, min_periods=m).mean()
    vol_long_avg = volume.rolling(window=long_window, min_periods=long_window).mean()

    ma_long = close.rolling(window=long_window, min_periods=long_window).mean()

    out = pd.DataFrame(index=df.index)
    out["returns"] = returns
    out["rv_short"] = rv_short
    out["rv_long"] = rv_long
    out["rv_ratio"] = rv_ratio
    out["vol_short_avg"] = vol_short_avg
    out["vol_long_avg"] = vol_long_avg
    out["ma_long"] = ma_long

    return out


def generate_signals(df, m, long_mult, c, exit_mult, max_hold):
    ind = indicators(df, m, long_mult, c, exit_mult, max_hold)

    close = df["close"]
    rv_ratio = ind["rv_ratio"]
    vol_short_avg = ind["vol_short_avg"]
    vol_long_avg = ind["vol_long_avg"]
    ma_long = ind["ma_long"]

    base_entry = (
        (rv_ratio < c)
        & (vol_short_avg < vol_long_avg)
        & (close > ma_long)
    ).fillna(False)

    regime_break = (rv_ratio > exit_mult).fillna(False)
    below_ma = (close < ma_long).fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    be = base_entry.to_numpy()
    rb = regime_break.to_numpy()
    bm = below_ma.to_numpy()

    in_position = False
    bars_in_pos = 0

    for i in range(n):
        if in_position:
            bars_in_pos += 1
            if rb[i] or bm[i] or bars_in_pos >= max_hold:
                exits[i] = True
                in_position = False
                bars_in_pos = 0
        else:
            if be[i]:
                entries[i] = True
                in_position = True
                bars_in_pos = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits