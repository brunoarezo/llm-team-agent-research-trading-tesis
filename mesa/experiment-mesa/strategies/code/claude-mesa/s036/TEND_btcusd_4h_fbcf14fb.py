import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "w": (8, 40, "int"),
    "k": (0.5, 2.5, "float"),
    "nh": (2, 6, "int"),
    "hold": (6, 30, "int"),
}

_LIQ_ORDER = [16, 12, 20, 8, 4, 0]


def _liquid_hours(nh):
    nh = int(round(nh))
    nh = max(2, min(6, nh))
    return set(_LIQ_ORDER[:nh])


def _in_liquid_mask(df, nh):
    hours = _liquid_hours(nh)
    hour_of_day = df.index.hour
    dow = df.index.dayofweek
    is_weekday = dow < 5
    is_liquid_hour = pd.Series(hour_of_day, index=df.index).isin(hours).values
    return pd.Series(is_weekday & is_liquid_hour, index=df.index)


def indicators(df, w, k, nh, hold):
    w = int(round(w))
    nh = int(round(nh))
    hold = int(round(hold))

    close = df["close"]
    log_ret = np.log(close / close.shift(1))

    in_L = _in_liquid_mask(df, nh)

    # retorno solo si la barra de llegada pertenece a L; si no, es 0 (no aporta)
    ret_masked = log_ret.where(in_L, 0.0)

    r_inst = ret_masked.rolling(window=w, min_periods=w).sum()

    # desviacion tipica sobre las ultimas 3*w barras de L (usando los mismos retornos enmascarados)
    s = ret_masked.rolling(window=3 * w, min_periods=3 * w).std(ddof=0)

    threshold = k * s * math.sqrt(w)

    out = pd.DataFrame(index=df.index)
    out["r_inst"] = r_inst
    out["s"] = s
    out["threshold"] = threshold
    out["in_liquid"] = in_L
    return out


def generate_signals(df, w, k, nh, hold):
    w = int(round(w))
    k = float(k)
    nh = int(round(nh))
    hold = int(round(hold))
    hold = max(1, min(24, hold))

    ind = indicators(df, w, k, nh, hold)
    r_inst = ind["r_inst"]
    threshold = ind["threshold"]
    in_L = ind["in_liquid"]

    n = len(df)
    hour_of_day = df.index.hour.values

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    r_vals = r_inst.values
    thr_vals = threshold.values
    in_L_vals = in_L.values
    valid = ~(pd.isna(r_vals) | pd.isna(thr_vals))

    in_position = False
    entry_idx = -1
    pending_exit_idx = -1  # salida ya decidida (por tenencia o por reversion), a ejecutar cuando corresponda

    i = 0
    while i < n:
        if not in_position:
            if (
                valid[i]
                and in_L_vals[i]
                and hour_of_day[i] != 0
                and r_vals[i] > thr_vals[i]
            ):
                entries[i] = True
                in_position = True
                entry_idx = i
        else:
            bars_held = i - entry_idx
            reverted = valid[i] and r_vals[i] < 0.0
            time_up = bars_held >= hold
            if reverted or time_up:
                # decidir salida, con desplazamiento fijo si la barra es hora 00
                if hour_of_day[i] == 0 and i + 1 < n:
                    exits[i + 1] = True
                    in_position = False
                    i += 1
                else:
                    exits[i] = True
                    in_position = False
        i += 1

    # si queda posicion abierta al final, cerrar en la ultima barra disponible
    if in_position and not exits.any():
        exits[-1] = True

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s