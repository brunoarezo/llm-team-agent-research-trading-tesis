import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "k": (6, 36, "int"),
    "a": (0.3, 1.4, "float"),
    "hold_mult": (1.5, 4.5, "float"),
}


def indicators(df, k, a, hold_mult):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    k = int(k)

    # Techo rodante en bloques disjuntos de highs
    H_k = high.rolling(window=k, min_periods=k).max()
    H_prev = H_k.shift(k)

    S = H_k - H_prev

    # ATR14 calculado con datos cerrados, luego desplazado k barras para
    # usar solo informacion disponible hasta t-k (sin mirar al futuro)
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low).abs(),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr14 = tr.rolling(window=14, min_periods=14).mean()
    A_tk = atr14.shift(k)

    threshold = a * A_tk * math.sqrt(k)
    cond = S >= threshold

    out = pd.DataFrame(index=df.index)
    out["H_k"] = H_k
    out["H_prev"] = H_prev
    out["S"] = S
    out["A_tk"] = A_tk
    out["threshold"] = threshold
    out["cond"] = cond.astype(float)

    return out


def generate_signals(df, k, a, hold_mult):
    k = int(k)
    ind = indicators(df, k, a, hold_mult)
    cond = ind["cond"].fillna(0).astype(bool)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    cond_vals = cond.values
    high = df["high"].values
    low = df["low"].values
    close = df["close"].values
    atr14 = ind["A_tk"]  # not used directly for exit; need ATR at entry bar, not shifted

    # ATR14 (no desplazado) para congelar en la barra de entrada
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        (df["high"] - df["low"]).abs(),
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr14_live = tr.rolling(window=14, min_periods=14).mean().values

    hours = None
    if hasattr(df.index, "hour"):
        hours = df.index.hour
    else:
        try:
            hours = pd.DatetimeIndex(df.index).hour
        except Exception:
            hours = np.full(n, -1)

    max_hold = int(round(hold_mult * k))
    if max_hold > 108:
        max_hold = 108

    in_position = False
    entry_idx = -1
    P0 = np.nan
    A0 = np.nan

    for t in range(1, n):
        if in_position:
            bars_held = t - entry_idx
            stop_hit = low[t] <= (P0 - 2.5 * A0)
            time_hit = bars_held >= max_hold

            if stop_hit or time_hit:
                # guarda de medianoche: si esta barra es 00:00, trasladar
                # la salida a la siguiente barra operable
                if hours[t] == 0 and t + 1 < n:
                    continue
                exits.iloc[t] = True
                in_position = False
                entry_idx = -1
                P0 = np.nan
                A0 = np.nan
            continue

        # buscar entrada solo en el cruce
        if not cond_vals[t - 1] and cond_vals[t]:
            # guarda de medianoche en la entrada
            if hours[t] == 0:
                continue
            if np.isnan(atr14_live[t]):
                continue
            entries.iloc[t] = True
            in_position = True
            entry_idx = t
            P0 = close[t]
            A0 = atr14_live[t]

    return entries, exits