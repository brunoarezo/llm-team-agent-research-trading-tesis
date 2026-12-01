import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_atr": (5, 30, "int"),
    "lookback": (50, 250, "int"),
    "pct_bajo": (0.05, 0.30, "float"),
    "ma_n": (20, 150, "int"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, n_atr, lookback, pct_bajo, ma_n, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    rango_n = tr.rolling(window=n_atr, min_periods=n_atr).mean()

    rango_pct_rank = rango_n.rolling(window=lookback, min_periods=lookback).apply(
        lambda x: (x < x[-1]).sum() / len(x), raw=True
    )

    rango_mediana = rango_n.rolling(window=lookback, min_periods=lookback).median()

    ma_close = close.rolling(window=ma_n, min_periods=ma_n).mean()

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["rango_n"] = rango_n
    out["rango_pct_rank"] = rango_pct_rank
    out["rango_mediana"] = rango_mediana
    out["ma_close"] = ma_close
    return out


def generate_signals(df, n_atr, lookback, pct_bajo, ma_n, hold_max):
    ind = indicators(df, n_atr, lookback, pct_bajo, ma_n, hold_max)
    close = df["close"]

    rango_n = ind["rango_n"]
    rango_pct_rank = ind["rango_pct_rank"]
    rango_mediana = ind["rango_mediana"]
    ma_close = ind["ma_close"]

    valid = rango_n.notna() & rango_pct_rank.notna() & rango_mediana.notna() & ma_close.notna()

    contraccion_extrema = rango_pct_rank <= pct_bajo
    tendencia_alcista = close > ma_close

    entries_raw = valid & contraccion_extrema & tendencia_alcista

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    entries_arr = entries_raw.to_numpy()
    rango_n_arr = rango_n.to_numpy()
    rango_mediana_arr = rango_mediana.to_numpy()
    valid_arr = valid.to_numpy()

    entries_out = np.zeros(n, dtype=bool)
    exits_out = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entries_arr[i]:
                entries_out[i] = True
                in_position = True
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            normalizado = valid_arr[i] and (rango_n_arr[i] >= rango_mediana_arr[i])
            if normalizado or bars_in_trade >= hold_max:
                exits_out[i] = True
                in_position = False
                bars_in_trade = 0

    entries = pd.Series(entries_out, index=df.index)
    exits = pd.Series(exits_out, index=df.index)

    return entries, exits