import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "run_len": (3, 8, "int"),
    "exit_frac": (0.3, 1.2, "float"),
    "hold_mult": (1, 5, "int"),
}


def indicators(df, run_len, exit_frac, hold_mult):
    close = df["close"]

    down = close < close.shift(1)

    # longitud de la racha de descensos estrictos consecutivos terminando en cada barra
    run_length = pd.Series(0, index=df.index, dtype=float)
    counter = 0
    vals = []
    for d in down.values:
        if d:
            counter += 1
        else:
            counter = 0
        vals.append(counter)
    run_length = pd.Series(vals, index=df.index, dtype=float)

    # cierre de origen de la racha (run_len barras atras del cierre actual)
    c0 = close.shift(run_len)

    # concesion total de la racha hasta la barra actual (solo valido donde run_length >= run_len)
    concession = c0 - close

    out = pd.DataFrame(index=df.index)
    out["run_length"] = run_length
    out["close_origin"] = c0
    out["concession"] = concession
    out["is_midnight"] = df.index.hour == 0
    return out


def generate_signals(df, run_len, exit_frac, hold_mult):
    close = df["close"]
    ind = indicators(df, run_len, exit_frac, hold_mult)

    run_length = ind["run_length"]
    close_origin = ind["close_origin"]
    is_midnight = ind["is_midnight"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entry_signal = (run_length >= run_len) & (~is_midnight) & close_origin.notna()

    in_position = False
    entry_idx = -1
    entry_close = np.nan
    target_price = np.nan
    max_hold_bars = 0

    idx_array = df.index

    for i in range(n):
        if not in_position:
            if entry_signal.iloc[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_close = close.iloc[i]
                c0 = close_origin.iloc[i]
                d_total = c0 - entry_close
                target_price = entry_close + exit_frac * d_total
                max_hold_bars = int(round(hold_mult * run_len))
        else:
            # condicion de salida por recuperacion de precio
            hit_target = close.iloc[i] >= target_price
            bars_held = i - entry_idx
            time_exit = bars_held >= max_hold_bars

            if hit_target or time_exit:
                exit_pos = i
                # si cae en barra de 00:00, posponer al cierre siguiente
                if is_midnight.iloc[exit_pos]:
                    if exit_pos + 1 < n:
                        exit_pos = exit_pos + 1
                    else:
                        exit_pos = n - 1
                exits.iloc[exit_pos] = True
                in_position = False
                entry_idx = -1
                entry_close = np.nan
                target_price = np.nan

    return entries, exits