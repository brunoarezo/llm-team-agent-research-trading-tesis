import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "w": (8, 30, "int"),
    "d": (0.4, 2.0, "float"),
    "h": (3, 12, "int"),
    "tgt": (0.8, 4.0, "float"),
}


def indicators(df, w, d, h, tgt):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)

    # Ventana de w barras ya cerradas (excluye la barra actual): usar shift(1)
    tc = close.shift(1).rolling(window=w, min_periods=w).max()
    tc3 = close.shift(1).rolling(window=3, min_periods=3).max()
    trm = tr.shift(1).rolling(window=w, min_periods=w).mean()

    fresh_top = (tc3 >= tc)
    concession = tc - close

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["tc"] = tc
    out["tc3"] = tc3
    out["trm"] = trm
    out["fresh_top"] = fresh_top.astype(float)
    out["concession"] = concession
    out["concession_ratio"] = concession / trm
    return out


def generate_signals(df, w, d, h, tgt):
    close = df["close"]
    low = df["low"]

    ind = indicators(df, w, d, h, tgt)
    tc = ind["tc"]
    trm = ind["trm"]
    fresh_top = ind["fresh_top"] > 0.5
    concession = ind["concession"]

    not_midnight = df.index.hour != 0

    cond1 = fresh_top
    cond2 = concession >= d * trm
    cond3 = pd.Series(not_midnight, index=df.index)

    valid = tc.notna() & trm.notna()

    entry_signal_raw = cond1 & cond2 & cond3 & valid

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_price = 0.0
    entry_trm = 0.0
    entry_idx = -1
    struct_floor = -np.inf
    bars_held = 0

    close_vals = close.values
    low_vals = low.values
    entry_raw_vals = entry_signal_raw.values
    hours = df.index.hour.values

    for i in range(n):
        if in_position:
            bars_held += 1
            target_price = entry_price + tgt * entry_trm
            hit_target = close_vals[i] >= target_price
            hit_structural = close_vals[i] < struct_floor
            hit_time = bars_held >= h

            if hit_target or hit_structural or hit_time:
                if hours[i] == 0:
                    # Se posterga la salida; se marcará en la siguiente barra
                    # de las 04:00 (la barra inmediatamente posterior en un
                    # calendario de 4h). No se cierra aquí.
                    pending_exit = True
                else:
                    exits.iloc[i] = True
                    in_position = False
                    pending_exit = False
            else:
                pending_exit = False

            if in_position and not pending_exit:
                pass
            elif in_position and pending_exit:
                # marcar para cerrar en la siguiente barra disponible
                for j in range(i + 1, n):
                    if hours[j] != 0:
                        exits.iloc[j] = True
                        in_position = False
                        break
                    else:
                        continue
        else:
            if entry_raw_vals[i] and i >= 3:
                entries.iloc[i] = True
                in_position = True
                entry_price = close_vals[i]
                entry_trm = trm.iloc[i]
                entry_idx = i
                struct_floor = low_vals[i - 3:i].min()
                bars_held = 0

    return entries, exits