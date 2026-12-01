import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n": (5, 45, "int"),
    "p": (0.15, 0.75, "float"),
    "hold": (10, 52, "int"),
}


def indicators(df, n, p, hold):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    rng = high - low
    valid = rng > 0

    pos = pd.Series(np.nan, index=df.index)
    pos[valid] = (close[valid] - low[valid]) / rng[valid]

    bajo = pd.Series(np.nan, index=df.index)
    bajo[valid] = (pos[valid] < 0.33).astype(float)

    # S_t = fraccion de barras bajas en ventana de n barras validas
    valid_count = valid.rolling(window=n, min_periods=1).sum()
    bajo_filled = bajo.fillna(0.0)
    bajo_sum = bajo_filled.rolling(window=n, min_periods=1).sum()

    S = pd.Series(np.nan, index=df.index)
    has_valid = valid_count > 0
    S[has_valid] = bajo_sum[has_valid] / valid_count[has_valid]

    out = pd.DataFrame(index=df.index)
    out["pos"] = pos
    out["bajo"] = bajo
    out["S"] = S
    out["valid_count"] = valid_count
    return out


def generate_signals(df, n, p, hold):
    ind = indicators(df, n, p, hold)
    S = ind["S"]

    n_bars = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    # hora de broker: índice datetime
    idx = df.index
    try:
        hours = idx.hour
    except AttributeError:
        hours = pd.to_datetime(idx).hour

    is_midnight = (hours == 0)

    # umbral dinamico: percentil p de S sobre las 500 barras cerradas
    # ANTERIORES a t (ventana 500, no incluye t)
    WINDOW = 500

    in_position = False
    bars_held = 0
    entry_pending = False  # senal pendiente de ejecutar tras medianoche

    S_vals = S.values
    n_total = len(S_vals)

    for i in range(n_total):
        if in_position:
            bars_held += 1
            if bars_held >= hold:
                if is_midnight[i]:
                    # postergar salida hasta la siguiente barra de 04:00
                    # se mantiene in_position=True y se sigue contando;
                    # buscamos la proxima barra no-medianoche
                    continue
                else:
                    exits.iloc[i] = True
                    in_position = False
                    bars_held = 0
            continue

        # no hay posicion abierta: evaluar señal de entrada
        if i < WINDOW:
            continue

        s_t = S_vals[i]
        if np.isnan(s_t):
            continue

        hist = S_vals[i - WINDOW:i]
        hist_valid = hist[~np.isnan(hist)]
        if len(hist_valid) == 0:
            continue

        threshold = np.quantile(hist_valid, 1 - p)
        signal = s_t >= threshold

        if not signal:
            continue

        if is_midnight[i]:
            # ejecutar en la siguiente barra de 04:00, si alli se cumple
            # buscamos la siguiente barra (asumimos que es 04:00)
            if i + 1 < n_total:
                s_next = S_vals[i + 1]
                if np.isnan(s_next):
                    continue
                hist2 = S_vals[max(0, i + 1 - WINDOW):i + 1]
                hist2_valid = hist2[~np.isnan(hist2)]
                if len(hist2_valid) == 0:
                    continue
                threshold2 = np.quantile(hist2_valid, 1 - p)
                if s_next >= threshold2 and not is_midnight[i + 1]:
                    entries.iloc[i + 1] = True
                    in_position = True
                    bars_held = 0
            continue
        else:
            entries.iloc[i] = True
            in_position = True
            bars_held = 0

    return entries, exits