import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n": (5, 30, "int"),          # ventana de la media/desviación móvil
    "k": (1.0, 3.0, "float"),     # multiplicador de la banda de desviación
    "atr_n": (5, 30, "int"),      # ventana del ATR
    "max_atr": (1.0, 4.0, "float"),  # filtro: TR de la última barra vs ATR
    "hold_max": (5, 60, "int"),   # barras máximas en posición
}


def indicators(df, n, k, atr_n, max_atr, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma = close.rolling(window=n, min_periods=n).mean()
    std = close.rolling(window=n, min_periods=n).std()
    lower_band = sma - k * std

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()

    ret = close.diff()

    out = pd.DataFrame(
        {
            "sma": sma,
            "std": std,
            "lower_band": lower_band,
            "true_range": tr,
            "atr": atr,
            "ret": ret,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n, k, atr_n, max_atr, hold_max):
    ind = indicators(df, n, k, atr_n, max_atr, hold_max)

    close = df["close"].to_numpy(dtype=float, copy=True)
    sma = ind["sma"].to_numpy(dtype=float, copy=True)
    lower_band = ind["lower_band"].to_numpy(dtype=float, copy=True)
    tr = ind["true_range"].to_numpy(dtype=float, copy=True)
    atr = ind["atr"].to_numpy(dtype=float, copy=True)
    ret = ind["ret"].to_numpy(dtype=float, copy=True)

    n_bars = len(df)

    # condición de entrada (vectorizada, solo con datos hasta la barra actual)
    below_band = close < lower_band
    two_neg_bars = (ret < 0) & (np.concatenate(([np.nan], ret[:-1])) < 0)
    tr_ok = tr <= (max_atr * atr)
    valid = ~np.isnan(lower_band) & ~np.isnan(atr) & ~np.isnan(ret)

    entry_cond = below_band & two_neg_bars & tr_ok & valid

    # cruce del cierre por encima de la sma
    prev_close = np.concatenate(([np.nan], close[:-1]))
    prev_sma = np.concatenate(([np.nan], sma[:-1]))
    cross_above = (
        ~np.isnan(prev_close)
        & ~np.isnan(prev_sma)
        & ~np.isnan(sma)
        & (prev_close < prev_sma)
        & (close >= sma)
    )

    entries = np.zeros(n_bars, dtype=bool)
    exits = np.zeros(n_bars, dtype=bool)

    in_position = False
    bars_held = 0

    for i in range(n_bars):
        if in_position:
            bars_held += 1
            if cross_above[i] or bars_held >= hold_max:
                exits[i] = True
                in_position = False
                bars_held = 0
        else:
            if entry_cond[i]:
                entries[i] = True
                in_position = True
                bars_held = 0

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)

    return entries_s, exits_s