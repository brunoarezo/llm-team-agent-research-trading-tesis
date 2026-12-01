import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "k": (3, 10, "int"),
    "a": (0.15, 0.55, "float"),
    "hold_mult": (2, 7, "int"),
}


def indicators(df, k, a, hold_mult):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)

    atr_raw = tr.rolling(window=14, min_periods=14).mean()

    # ATR calculado SOLO con barras cerradas hasta t-k inclusive.
    atr_lagged = atr_raw.shift(k)

    # L(t) = max de highs entre t-k y t-1 (k barras previas, sin incluir t)
    rolling_high = high.rolling(window=k, min_periods=k).max()
    level = rolling_high.shift(1)

    buffer = a * atr_lagged * math.sqrt(k)

    threshold = level + buffer

    bar_range = (high - low)
    upper_half_cut = high - 0.5 * bar_range

    cond = (close >= threshold) & (close >= upper_half_cut)

    out = pd.DataFrame(index=df.index)
    out["atr_lagged"] = atr_lagged
    out["level"] = level
    out["buffer"] = buffer
    out["threshold"] = threshold
    out["upper_half_cut"] = upper_half_cut
    out["cond"] = cond.astype(float)
    return out


def generate_signals(df, k, a, hold_mult):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    n = len(df)

    ind = indicators(df, k, a, hold_mult)
    cond = ind["cond"].fillna(0).astype(bool)

    cond_prev = cond.shift(1).fillna(False)

    cross_up = cond & (~cond_prev)

    # Guarda de medianoche: si la hora del indice es 00:00, se descarta la senal
    try:
        hours = df.index.hour
        is_midnight = (hours == 0)
    except AttributeError:
        is_midnight = np.zeros(n, dtype=bool)

    cross_up = cross_up & (~pd.Series(is_midnight, index=df.index))

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_vals = close.values
    high_vals = high.values
    low_vals = low.values
    atr_vals = ind["atr_lagged"].values
    midnight_vals = np.asarray(is_midnight)
    cross_vals = cross_up.values

    hold_bars = int(round(hold_mult * k))
    if hold_bars < 1:
        hold_bars = 1

    in_position = False
    entry_idx = -1
    p0 = np.nan
    a0 = np.nan

    i = 0
    while i < n:
        if not in_position:
            if cross_vals[i]:
                # Entrada solo si tenemos ATR valido en la barra de entrada
                # (usamos ATR14 estandar calculado hasta la barra actual, no el rezagado)
                entries[i] = True
                in_position = True
                entry_idx = i
                p0 = close_vals[i]
                # A0 = ATR14 en la barra de entrada (no el rezagado k barras)
                # recomputamos ATR14 estandar hasta t para congelarlo
                a0 = _atr14_at(high_vals, low_vals, close_vals, i)
        else:
            t_minus_e = i - entry_idx
            stop_hit = False
            if not np.isnan(a0):
                stop_level = p0 - 2.5 * a0
                if low_vals[i] <= stop_level:
                    stop_hit = True
            hold_hit = t_minus_e >= hold_bars

            if stop_hit or hold_hit:
                if midnight_vals[i]:
                    # diferir salida a la siguiente barra operable
                    pass
                else:
                    exits[i] = True
                    in_position = False
                    entry_idx = -1
                    p0 = np.nan
                    a0 = np.nan
            elif in_position and (stop_hit or hold_hit):
                pass
        i += 1

    # Segunda pasada: manejar diferimiento de salida por medianoche
    # Si quedo posicion abierta con condicion de salida cumplida en barra de medianoche,
    # se difiere al cierre de la siguiente barra operable.
    in_position = False
    entry_idx = -1
    p0 = np.nan
    a0 = np.nan
    pending_exit = False

    entries2 = np.zeros(n, dtype=bool)
    exits2 = np.zeros(n, dtype=bool)

    i = 0
    while i < n:
        if not in_position:
            if cross_vals[i]:
                entries2[i] = True
                in_position = True
                entry_idx = i
                p0 = close_vals[i]
                a0 = _atr14_at(high_vals, low_vals, close_vals, i)
                pending_exit = False
        else:
            if pending_exit:
                if midnight_vals[i]:
                    pass
                else:
                    exits2[i] = True
                    in_position = False
                    entry_idx = -1
                    p0 = np.nan
                    a0 = np.nan
                    pending_exit = False
            else:
                t_minus_e = i - entry_idx
                stop_hit = False
                if not np.isnan(a0):
                    stop_level = p0 - 2.5 * a0
                    if low_vals[i] <= stop_level:
                        stop_hit = True
                hold_hit = t_minus_e >= hold_bars

                if stop_hit or hold_hit:
                    if midnight_vals[i]:
                        pending_exit = True
                    else:
                        exits2[i] = True
                        in_position = False
                        entry_idx = -1
                        p0 = np.nan
                        a0 = np.nan
        i += 1

    entries_series = pd.Series(entries2, index=df.index)
    exits_series = pd.Series(exits2, index=df.index)

    return entries_series, exits_series


def _atr14_at(high_vals, low_vals, close_vals, idx):
    # Calcula ATR14 estandar usando solo datos hasta idx (inclusive), sin look-ahead.
    window = 14
    start = idx - window + 1
    if start < 1:
        return np.nan
    trs = []
    for j in range(start, idx + 1):
        hl = high_vals[j] - low_vals[j]
        hc = abs(high_vals[j] - close_vals[j - 1])
        lc = abs(low_vals[j] - close_vals[j - 1])
        trs.append(max(hl, hc, lc))
    if len(trs) < window:
        return np.nan
    return float(np.mean(trs))