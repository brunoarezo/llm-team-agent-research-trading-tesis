import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "w": (12, 36, "int"),
    "p": (1.5, 4.5, "float"),
    "hold_mult": (0.4, 1.0, "float"),
}


def indicators(df, w, p, hold_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # ATR de 100 barras, metodo Wilder, sobre toda la historia disponible
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1.0 / 100, adjust=False, min_periods=100).mean()
    atrp = atr / close

    n = len(df)
    prev_window_max = pd.Series(np.nan, index=df.index)
    purge = pd.Series(np.nan, index=df.index)

    close_vals = close.values
    for i in range(n):
        start = i - w + 1
        if start < 0:
            continue
        # ventana W = t-w+1 .. t-1, excluyendo la barra actual
        if start > i - 1:
            continue
        window = close_vals[start:i]  # indices start..i-1
        if len(window) == 0:
            continue
        prev_window_max.iloc[i] = window.max()

        j_rel = int(np.argmin(window))  # indice relativo del minimo
        if j_rel == 0:
            purge.iloc[i] = 0.0
        else:
            pico_previo = window[:j_rel].max()
            close_j = window[j_rel]
            if pico_previo > 0:
                purge.iloc[i] = (pico_previo - close_j) / pico_previo
            else:
                purge.iloc[i] = 0.0

    required_purge = p * atrp * math.sqrt(w / 24.0)

    result = pd.DataFrame(index=df.index)
    result["atrp"] = atrp
    result["prev_window_max"] = prev_window_max
    result["purge"] = purge
    result["required_purge"] = required_purge
    result["ceiling_reconquered"] = close >= prev_window_max
    result["purge_ok"] = purge >= required_purge

    return result


def generate_signals(df, w, p, hold_mult):
    close = df["close"]
    ind = indicators(df, w, p, hold_mult)

    idx = df.index
    n = len(idx)

    # Horas de broker operables: 4, 8, 12, 16, 20. La de 00:00 nunca se opera
    # ni se usa como barra de decision.
    hours = idx.hour
    tradable = pd.Series(hours.isin([4, 8, 12, 16, 20]), index=idx)

    raw_long = ind["ceiling_reconquered"] & ind["purge_ok"] & ind["purge"].notna()

    hold = int(max(8, min(round(hold_mult * w), 36)))

    entries = pd.Series(False, index=idx)
    exits = pd.Series(False, index=idx)

    in_position = False
    entry_i = -1

    close_vals = close.values
    tradable_vals = tradable.values
    raw_long_vals = raw_long.values
    hour_vals = hours.values

    for i in range(n):
        if in_position:
            # evaluar condiciones de salida solo en barras operables;
            # si cae en medianoche, se posterga al cierre de 04:00
            if tradable_vals[i]:
                time_exit = (i - entry_i) >= hold
                breakdown_exit = False
                if i >= 3:
                    recent_min = close_vals[i - 3:i].min()
                    breakdown_exit = close_vals[i] < recent_min
                if time_exit or breakdown_exit:
                    exits.iloc[i] = True
                    in_position = False
            continue

        if tradable_vals[i] and raw_long_vals[i]:
            entries.iloc[i] = True
            in_position = True
            entry_i = i

    return entries, exits