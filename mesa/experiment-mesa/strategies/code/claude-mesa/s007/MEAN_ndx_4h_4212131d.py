import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "imp_hi": (0.4, 1.1, "float"),
    "n_fall": (3, 10, "int"),
    "stop_pct": (0.006, 0.030, "float"),
}

FALL_THRESHOLD = -0.010  # constante, no parametro
HOLD_BARS = 10           # constante, no parametro
MEDIAN_WINDOW = 500      # constante, no parametro


def indicators(df, imp_hi, n_fall, stop_pct):
    close = df["close"]
    volume = df["volume"]

    r_fall = close / close.shift(n_fall) - 1.0
    vol_fall = volume.rolling(n_fall).sum()

    imp = r_fall.abs() / vol_fall.replace(0.0, np.nan)
    imp_med = imp.rolling(MEDIAN_WINDOW, min_periods=MEDIAN_WINDOW).median()
    imp_ratio = imp / imp_med

    out = pd.DataFrame(index=df.index)
    out["r_fall"] = r_fall
    out["vol_fall"] = vol_fall
    out["imp"] = imp
    out["imp_med"] = imp_med
    out["imp_ratio"] = imp_ratio
    out["target_price"] = close.shift(n_fall)
    return out


def generate_signals(df, imp_hi, n_fall, stop_pct):
    close = df["close"]
    ind = indicators(df, imp_hi, n_fall, stop_pct)

    r_fall = ind["r_fall"]
    imp_ratio = ind["imp_ratio"]
    target_price = ind["target_price"]

    # Identificar la hora de la barra para descartar entradas cuya ejecucion
    # (open de t+1) caeria en la barra de las 20:00->00:00
    hours = df.index.hour
    is_2000_bar = pd.Series(hours == 20, index=df.index)

    raw_signal = (r_fall <= FALL_THRESHOLD) & (imp_ratio <= imp_hi)
    raw_signal = raw_signal.fillna(False)

    # La entrada se ejecuta al open de t+1; si t es la barra de 20:00 se descarta
    entry_candidate = raw_signal & (~is_2000_bar)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_vals = close.values
    target_vals = target_price.values
    cand_vals = entry_candidate.values

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    target_val = np.nan
    stop_price = np.nan
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            hit_target = close_vals[i] >= target_val if not math.isnan(target_val) else False
            hit_stop = close_vals[i] <= stop_price
            hit_time = bars_held >= HOLD_BARS

            if hit_target or hit_stop or hit_time:
                exits[i] = True
                in_position = False
                entry_idx = -1
                bars_held = 0
            continue

        # No hay posicion abierta: evaluar señal generada en la barra anterior
        if i == 0:
            continue
        if cand_vals[i - 1]:
            tgt = target_vals[i - 1]
            if not math.isnan(tgt):
                entries[i] = True
                in_position = True
                entry_price = close_vals[i]
                target_val = tgt
                stop_price = entry_price * (1.0 - stop_pct)
                bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits