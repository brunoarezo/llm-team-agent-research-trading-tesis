import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "M": (5, 30, "int"),
    "PEN": (0.1, 1.5, "float"),
    "VOLM": (1.0, 3.0, "float"),
    "MAX_BARS": (5, 40, "int"),
}


def indicators(df, M, PEN, VOLM, MAX_BARS):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    # ATR(14) clásico, sin usar información futura
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(14, min_periods=14).mean()

    # L = mínimo de las M barras PREVIAS (excluye la barra actual -> shift(1))
    L = low.rolling(M, min_periods=M).min().shift(1)

    # Máximo de las M barras previas a la entrada -> objetivo de reversión completa
    H_target = high.rolling(M, min_periods=M).max().shift(1)

    # Cuánto perfora el low respecto a L, en unidades absolutas de precio
    penetration = L - low

    # Volumen relativo a la mediana de las últimas 30 barras (incluye la barra actual)
    vol_median30 = volume.rolling(30, min_periods=30).median()
    vol_ratio = volume / vol_median30

    return pd.DataFrame(
        {
            "L": L,
            "H_target": H_target,
            "atr14": atr14,
            "penetration": penetration,
            "vol_ratio": vol_ratio,
        },
        index=df.index,
    )


def generate_signals(df, M, PEN, VOLM, MAX_BARS):
    ind = indicators(df, M, PEN, VOLM, MAX_BARS)

    close = df["close"]
    low = df["low"]

    L = ind["L"]
    atr14 = ind["atr14"]
    penetration = ind["penetration"]
    vol_ratio = ind["vol_ratio"]
    H_target = ind["H_target"]

    cond_pen = penetration >= (PEN * atr14)
    cond_close_back = close > L
    cond_vol = vol_ratio >= VOLM
    valid = L.notna() & atr14.notna() & vol_ratio.notna() & H_target.notna()

    entry_signal = (cond_pen & cond_close_back & cond_vol & valid).fillna(False)

    n = len(df)
    close_arr = close.to_numpy()
    low_arr = low.to_numpy()
    H_target_arr = H_target.to_numpy()
    entry_signal_arr = entry_signal.to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_low = np.nan
    target = np.nan
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            hit_target = (not np.isnan(target)) and (close_arr[i] > target)
            hit_time = bars_held >= MAX_BARS
            hit_invalid = close_arr[i] < entry_low
            if hit_target or hit_time or hit_invalid:
                exits_arr[i] = True
                in_position = False
        else:
            if entry_signal_arr[i]:
                entries_arr[i] = True
                in_position = True
                entry_low = low_arr[i]
                target = H_target_arr[i]
                bars_held = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits