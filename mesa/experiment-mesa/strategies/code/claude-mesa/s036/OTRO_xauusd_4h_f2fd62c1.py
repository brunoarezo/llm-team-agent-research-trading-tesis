import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "k": (3, 12, "int"),
    "thr_w": (0.9, 1.3, "float"),
    "exit_w": (-0.8, -0.3, "float"),
    "hold_max": (3, 12, "int"),
}


def indicators(df, k, thr_w, exit_w, hold_max):
    close = df["close"]
    log_ret = np.log(close / close.shift(1))

    n = len(df)
    mean_a = np.full(n, np.nan)
    mean_b = np.full(n, np.nan)
    t_w = np.full(n, np.nan)

    r = log_ret.values

    for i in range(n):
        # Bloque A: k barras cerradas inmediatamente anteriores a la barra de decision i
        # Bloque B: k barras cerradas inmediatamente anteriores al bloque A
        a_start = i - k
        a_end = i  # exclusivo
        b_start = i - 2 * k
        b_end = i - k  # exclusivo

        if a_start < 0 or b_start < 0:
            continue

        block_a = r[a_start:a_end]
        block_b = r[b_start:b_end]

        if len(block_a) < k or len(block_b) < k:
            continue
        if np.any(np.isnan(block_a)) or np.any(np.isnan(block_b)):
            continue

        ma = block_a.mean()
        mb = block_b.mean()

        if k > 1:
            va = block_a.var(ddof=1)
            vb = block_b.var(ddof=1)
        else:
            va = np.nan
            vb = np.nan

        denom = math.sqrt((va / k) + (vb / k)) if not (np.isnan(va) or np.isnan(vb)) else np.nan

        mean_a[i] = ma
        mean_b[i] = mb

        if denom is not None and not np.isnan(denom) and denom != 0.0:
            t_w[i] = (ma - mb) / denom

    out = pd.DataFrame(
        {
            "log_ret": log_ret,
            "mean_a": mean_a,
            "mean_b": mean_b,
            "t_w": t_w,
        },
        index=df.index,
    )
    return out


def generate_signals(df, k, thr_w, exit_w, hold_max):
    ind = indicators(df, k, thr_w, exit_w, hold_max)
    t_w = ind["t_w"]
    mean_a = ind["mean_a"]

    n = len(df)
    hour = df.index.hour

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0
    pending_exit = False  # salida pospuesta por caer en hora 00

    t_vals = t_w.values
    ma_vals = mean_a.values
    hour_vals = hour.values

    for i in range(n):
        if in_position:
            bars_held += 1

        if in_position:
            tw_i = t_vals[i]
            exit_signal = pending_exit
            if not np.isnan(tw_i) and tw_i <= exit_w:
                exit_signal = True
            if bars_held >= hold_max:
                exit_signal = True

            if exit_signal:
                if hour_vals[i] == 0:
                    # trasladar al cierre de la siguiente barra operable
                    pending_exit = True
                else:
                    exits.iloc[i] = True
                    in_position = False
                    bars_held = 0
                    pending_exit = False
            continue

        # Solo evaluar entrada si no hay posicion abierta
        tw_i = t_vals[i]
        ma_i = ma_vals[i]

        if np.isnan(tw_i) or np.isnan(ma_i):
            continue

        cond_thr = tw_i >= thr_w
        cond_sign = ma_i > 0
        cond_hour = hour_vals[i] != 0

        if cond_thr and cond_sign and cond_hour:
            entries.iloc[i] = True
            in_position = True
            bars_held = 0
            pending_exit = False

    return entries, exits