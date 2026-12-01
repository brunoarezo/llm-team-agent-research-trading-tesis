import numpy as np
import pandas as pd
import math

PARAM_SPACE = {
    "L_rec": (10, 35, "int"),
    "ov_max": (0.30, 0.55, "float"),
    "hold_max": (20, 50, "int"),
}


def indicators(df, L_rec, ov_max, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_high = high.shift(1)
    prev_low = low.shift(1)

    # Solapamiento entre la barra actual y la anterior (sin mirar al futuro).
    overlap = (
        pd.concat([high, prev_high], axis=1).min(axis=1)
        - pd.concat([low, prev_low], axis=1).max(axis=1)
    ).clip(lower=0.0)
    tr = (high - low).clip(lower=0.0)

    window = 10  # ventana LITERAL
    overlap_sum = overlap.rolling(window).sum()
    tr_sum = tr.rolling(window).sum()

    ov = overlap_sum / tr_sum
    ov = ov.where(tr_sum > 0, other=np.nan)
    ov = ov.clip(lower=0.0, upper=1.0)

    # Techo de cierres: maximo de los L_rec cierres que terminan en t-1.
    roll_max_close_prev = close.shift(1).rolling(int(L_rec)).max()

    # Suelo candidato: minimo de los 14 cierres anteriores a la barra actual
    # (se usará, en la entrada efectiva, como el suelo fijo de esa operación).
    floor_prior_14 = close.shift(1).rolling(14).min()

    out = pd.DataFrame(
        {
            "overlap": overlap,
            "tr": tr,
            "ov": ov,
            "roll_max_close_prev": roll_max_close_prev,
            "floor_prior_14": floor_prior_14,
        },
        index=df.index,
    )
    return out


def generate_signals(df, L_rec, ov_max, hold_max):
    ind = indicators(df, L_rec, ov_max, hold_max)

    n = len(df)
    close = df["close"].to_numpy(dtype=float)
    ov = ind["ov"].to_numpy(dtype=float)
    roll_max_close_prev = ind["roll_max_close_prev"].to_numpy(dtype=float)
    floor_prior_14 = ind["floor_prior_14"].to_numpy(dtype=float)
    hour = np.asarray(df.index.hour)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    floor_level = np.nan
    pending_exit_bar = -1
    pending_entry_bar = -1

    t = 0
    while t < n:
        if in_position:
            if pending_exit_bar != -1:
                if t == pending_exit_bar:
                    exits[t] = True
                    in_position = False
                    pending_exit_bar = -1
                t += 1
                continue

            bars_held = t - entry_idx
            cond_floor = (not math.isnan(close[t])) and (not math.isnan(floor_level)) and close[t] < floor_level
            cond_hold = bars_held >= int(hold_max)

            if cond_floor or cond_hold:
                if hour[t] != 0:
                    exits[t] = True
                    in_position = False
                else:
                    if t + 1 < n:
                        pending_exit_bar = t + 1
                    # si no hay barra siguiente, no se puede ejecutar; se deja abierta
            t += 1
            continue

        # sin posicion abierta
        if pending_entry_bar != -1:
            if t == pending_entry_bar:
                fl = floor_prior_14[t]
                c = close[t]
                cancel = (not math.isnan(fl)) and (not math.isnan(c)) and (c < fl)
                if cancel:
                    pending_entry_bar = -1
                else:
                    entries[t] = True
                    in_position = True
                    entry_idx = t
                    floor_level = fl
                    pending_entry_bar = -1
                t += 1
                continue
            else:
                t += 1
                continue

        thr = roll_max_close_prev[t]
        ov_t = ov[t]
        c_t = close[t]
        raw_signal = (
            (not math.isnan(thr))
            and (not math.isnan(ov_t))
            and (not math.isnan(c_t))
            and (c_t > thr)
            and (ov_t <= ov_max)
        )

        if raw_signal:
            cand = t + 1
            if cand < n and hour[cand] == 0:
                cand += 1
            if cand < n:
                pending_entry_bar = cand

        t += 1

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s