import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "k": (5, 20, "int"),
    "a": (0.2, 1.2, "float"),
    "hold_mult": (3, 8, "int"),
}


def indicators(df, k, a, hold_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=14, min_periods=14).mean()

    # ATR rezagado k barras: solo datos cerrados hasta t-k
    atr_lag = atr.shift(k)

    s = close - close.shift(k)
    threshold = a * atr_lag * math.sqrt(k)
    cond = s >= threshold

    out = pd.DataFrame(index=df.index)
    out["S"] = s
    out["ATR_lag"] = atr_lag
    out["threshold"] = threshold
    out["cond"] = cond.astype(float)
    return out


def generate_signals(df, k, a, hold_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ind = indicators(df, k, a, hold_mult)
    cond = ind["cond"].fillna(0).astype(bool)
    cond_prev = cond.shift(1).fillna(False)

    cross_up = cond & (~cond_prev)

    is_midnight = pd.Series(df.index.hour == 0, index=df.index)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    p0 = np.nan
    a0 = np.nan
    stop_level = np.nan
    hold_bars = 0

    for i in range(n):
        if in_position:
            t_minus_e = i - entry_idx
            hit_stop = low.iloc[i] <= stop_level
            hit_time = t_minus_e >= hold_bars

            if hit_stop or hit_time:
                if is_midnight.iloc[i]:
                    # guarda de medianoche: trasladar al siguiente cierre operable
                    continue
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                continue

        if not in_position:
            if cross_up.iloc[i] and not is_midnight.iloc[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                p0 = close.iloc[i]
                a0_val = ind["ATR_lag"].iloc[i]
                # ATR0 congelado en la entrada: usamos ATR calculado hasta la barra de entrada
                # (recalculado localmente sin lag, solo con datos hasta i)
                # Para mantener "congelado en e", usamos ATR14 hasta la barra e (no rezagado)
                prev_close_full = close.shift(1)
                tr_full = pd.concat(
                    [
                        (high - low),
                        (high - prev_close_full).abs(),
                        (low - prev_close_full).abs(),
                    ],
                    axis=1,
                ).max(axis=1)
                atr_full = tr_full.rolling(window=14, min_periods=14).mean()
                a0 = atr_full.iloc[i]
                stop_level = p0 - 2.5 * a0
                hold_bars = round(hold_mult * k)

    return entries, exits