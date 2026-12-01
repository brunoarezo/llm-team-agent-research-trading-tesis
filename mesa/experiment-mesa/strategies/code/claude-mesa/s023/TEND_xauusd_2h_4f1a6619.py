import numpy as np
import pandas as pd
import math

PARAM_SPACE = {
    "m": (8, 30, "int"),
    "p": (1, 4, "int"),
    "hold": (4, 16, "int"),
}

# Horas de broker fijas ancladas a Londres/Nueva York (03:00-15:00 NY aprox).
# Constante, NO es parámetro: así lo exige la regla vigente de la celda.
_TRADABLE_HOURS = {10, 12, 14, 16, 18, 20}


def indicators(df, m, p, hold):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    open_ = df["open"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr20_raw = tr.rolling(window=20, min_periods=20).mean()

    # Techo H: maximo de high sobre m barras que terminan p barras antes de t,
    # es decir ventana [t-m-p, t-p-1]. rolling(m).max() en la fila j representa
    # [j-m+1, j]; necesitamos j = t-p-1 => shift(p+1).
    roll_high_m = high.rolling(window=m, min_periods=m).max()
    H = roll_high_m.shift(p + 1)

    # ATR20 y precio de referencia evaluados en el mismo punto que H
    # (sin usar nada posterior a t-p-1).
    atr20_ref = atr20_raw.shift(p + 1)
    close_ref = close.shift(p + 1)
    atr_pct = atr20_ref / close_ref  # fraccion (dispersion relativa)

    # Repisa: barras t-p .. t-1. rolling(p).max()/.min() en fila j representa
    # [j-p+1, j]; necesitamos j = t-1 => shift(1).
    roll_high_p = high.rolling(window=p, min_periods=p).max()
    roll_low_p = low.rolling(window=p, min_periods=p).min()
    shelf_high_max = roll_high_p.shift(1)
    shelf_low_min = roll_low_p.shift(1)

    # Banda escalada a la dispersion (y al largo de la repisa), aplicada al
    # nivel de precio H para que H - banda tenga unidades de precio.
    band = H * 1.5 * atr_pct * math.sqrt(p)
    threshold = H - band

    out = pd.DataFrame(
        {
            "atr20_pct": atr_pct * 100.0,
            "H": H,
            "shelf_high_max": shelf_high_max,
            "shelf_low_min": shelf_low_min,
            "band": band,
            "threshold": threshold,
            "close": close,
            "open": open_,
        },
        index=df.index,
    )
    return out


def generate_signals(df, m, p, hold):
    ind = indicators(df, m, p, hold)

    hour = df.index.hour
    tradable = pd.Series(np.isin(hour, list(_TRADABLE_HOURS)), index=df.index)

    H = ind["H"]
    threshold = ind["threshold"]
    shelf_high_max = ind["shelf_high_max"]
    shelf_low_min = ind["shelf_low_min"]
    close = df["close"]
    open_ = df["open"]

    valid = H.notna() & threshold.notna() & shelf_high_max.notna() & shelf_low_min.notna()

    cond1 = shelf_high_max < H  # ninguna barra de la repisa supero el techo
    cond2 = shelf_low_min > threshold  # minimos sostenidos sobre la banda
    cond3 = (close > H) & (close > open_)  # cierre rompe el techo, sin colchon

    raw_entry = valid & cond1 & cond2 & cond3 & tradable

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    pending_exit = False
    entry_threshold = None
    bars_held = 0

    raw_entry_arr = raw_entry.to_numpy()
    tradable_arr = tradable.to_numpy()
    close_arr = close.to_numpy()
    threshold_arr = threshold.to_numpy()

    for i in range(n):
        if in_position:
            bars_held += 1
            if not pending_exit:
                time_exit = bars_held >= hold
                hard_stop = bars_held >= 20
                invalidation = close_arr[i] < entry_threshold
                if time_exit or hard_stop or invalidation:
                    pending_exit = True
            if pending_exit and tradable_arr[i]:
                exits.iloc[i] = True
                in_position = False
                pending_exit = False
                entry_threshold = None
                bars_held = 0
        else:
            if raw_entry_arr[i] and tradable_arr[i]:
                entries.iloc[i] = True
                in_position = True
                pending_exit = False
                entry_threshold = threshold_arr[i]
                bars_held = 0

    return entries, exits