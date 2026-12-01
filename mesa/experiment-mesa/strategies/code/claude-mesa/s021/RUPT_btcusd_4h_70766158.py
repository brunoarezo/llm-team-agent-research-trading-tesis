import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "k": (4, 10, "int"),
    "a": (0.1, 0.6, "float"),
    "hold_mult": (3, 6, "int"),
}


def indicators(df, k, a, hold_mult):
    j = math.ceil(k / 2)

    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr14 = tr.rolling(14).mean()

    # ATR calculado SOLO con barras cerradas hasta t-k inclusive
    A = atr14.shift(k)

    # Lold(t) = max(high[t-k..t-1-j])  (ventana de tamaño k-j)
    win_old = k - j
    Lold = high.shift(1 + j).rolling(win_old).max()

    # Rrec(t) = max(high[t-j..t-1])  (ventana de tamaño j)
    Rrec = high.shift(1).rolling(j).max()

    threshold = Lold - a * A * math.sqrt(j)
    cond = (Rrec <= threshold) & (close > Lold)
    cond = cond.fillna(False)

    out = pd.DataFrame(index=df.index)
    out["A"] = A
    out["Lold"] = Lold
    out["Rrec"] = Rrec
    out["threshold"] = threshold
    out["cond"] = cond
    return out


def generate_signals(df, k, a, hold_mult):
    j = math.ceil(k / 2)
    n = len(df)

    ind = indicators(df, k, a, hold_mult)
    cond = ind["cond"]
    A = ind["A"]
    close = df["close"]
    low = df["low"]

    cond_prev = cond.shift(1).fillna(False)
    raw_cross = (~cond_prev) & cond

    # Guarda de medianoche: descartar señales en la barra de las 00:00 del broker
    idx = df.index
    if isinstance(idx, pd.DatetimeIndex):
        midnight_mask = (idx.hour == 0)
    else:
        midnight_mask = pd.Series(False, index=idx)
    midnight_mask = pd.Series(midnight_mask, index=idx)

    raw_cross = raw_cross & (~midnight_mask)

    entries = pd.Series(False, index=idx)
    exits = pd.Series(False, index=idx)

    close_vals = close.values
    low_vals = low.values
    A_vals = A.values
    cross_vals = raw_cross.values
    midnight_vals = midnight_mask.values

    hold_bars = round(hold_mult * k)

    in_position = False
    entry_idx = -1
    P0 = np.nan
    A0 = np.nan

    for t in range(n):
        if not in_position:
            if cross_vals[t]:
                entries.iat[t] = True
                in_position = True
                entry_idx = t
                P0 = close_vals[t]
                A0 = A_vals[t]
        else:
            bars_held = t - entry_idx
            stop_hit = False
            if not np.isnan(A0):
                stop_hit = low_vals[t] <= (P0 - 2.5 * A0)
            time_hit = bars_held >= hold_bars

            if stop_hit or time_hit:
                if midnight_vals[t]:
                    # diferir al cierre de la siguiente barra operable
                    continue
                exits.iat[t] = True
                in_position = False
                entry_idx = -1
                P0 = np.nan
                A0 = np.nan

    return entries, exits