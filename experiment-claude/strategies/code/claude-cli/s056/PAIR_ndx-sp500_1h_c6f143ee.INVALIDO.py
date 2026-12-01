import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "L": (20, 200, "int"),          # ventana para media/mediana de largo plazo de r y d
    "V": (10, 100, "int"),          # ventana para normalizar volumen y para std de los saltos de r
    "k": (1.0, 4.0, "float"),       # múltiplo de la desviación típica del salto que define "shock"
    "umbral_act": (0.2, 2.0, "float"),  # umbral de desequilibrio de actividad entre las dos patas
    "hold_max": (2, 20, "int"),     # barras máximas en posición antes de forzar salida
}


def _session_mask(index):
    # Solo barras dentro del horario de contado americano (asume índice horario en hora local ET)
    if hasattr(index, "hour"):
        hours = index.hour
        return pd.Series((hours >= 9) & (hours <= 15), index=index)
    return pd.Series(True, index=index)


def indicators(df_a, df_b, L, V, k, umbral_act, hold_max):
    close_a = df_a["close"].astype(float)
    close_b = df_b["close"].astype(float)
    vol_a = df_a["volume"].astype(float)
    vol_b = df_b["volume"].astype(float)

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    r = log_a - log_b

    mean_r = r.rolling(L, min_periods=L).mean()
    d = r - mean_r
    median_d = d.rolling(L, min_periods=L).median()

    delta_r = r.diff()
    std_delta = delta_r.rolling(V, min_periods=V).std()

    mean_vol_a = vol_a.rolling(V, min_periods=V).mean()
    mean_vol_b = vol_b.rolling(V, min_periods=V).mean()

    ratio_a = (vol_a / mean_vol_a).replace([np.inf, -np.inf], np.nan)
    ratio_b = (vol_b / mean_vol_b).replace([np.inf, -np.inf], np.nan)
    ratio_a = ratio_a.where(ratio_a > 0)
    ratio_b = ratio_b.where(ratio_b > 0)

    a_t = np.log(ratio_a) - np.log(ratio_b)

    session = _session_mask(r.index)

    out = pd.DataFrame(index=r.index)
    out["r"] = r
    out["mean_r"] = mean_r
    out["d"] = d
    out["median_d"] = median_d
    out["delta_r"] = delta_r
    out["std_delta"] = std_delta
    out["a_t"] = a_t
    out["session"] = session
    return out


def generate_signals(df_a, df_b, L, V, k, umbral_act, hold_max):
    ind = indicators(df_a, df_b, L, V, k, umbral_act, hold_max)
    idx = ind.index
    n = len(idx)

    r = ind["r"]
    d = ind["d"]
    median_d = ind["median_d"]
    delta_r = ind["delta_r"]
    std_delta = ind["std_delta"]
    a_t = ind["a_t"]
    session = ind["session"].fillna(False).astype(bool)

    jump_up = (delta_r > 0) & (delta_r.abs() > (k * std_delta))
    jump_down = (delta_r < 0) & (delta_r.abs() > (k * std_delta))
    activity_shock = a_t.abs() > umbral_act

    cheap = (jump_down & activity_shock & (d < median_d) & session).fillna(False)
    expensive = (jump_up & activity_shock & (d > median_d) & session).fillna(False)

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    if hasattr(idx, "normalize"):
        day_arr = idx.normalize().values
    else:
        day_arr = np.zeros(n)

    r_vals = r.values
    session_vals = session.values
    cheap_vals = cheap.values
    expensive_vals = expensive.values

    position = 0  # 0 flat, 1 largo spread, -1 corto spread
    anchor = None
    bars_held = 0

    for i in range(n):
        is_last_session_bar = False
        if session_vals[i]:
            if i == n - 1:
                is_last_session_bar = True
            else:
                same_day = day_arr[i + 1] == day_arr[i]
                next_in_session = session_vals[i + 1]
                if (not same_day) or (not next_in_session):
                    is_last_session_bar = True

        if position != 0:
            bars_held += 1
            force_close = is_last_session_bar or (bars_held >= hold_max)
            if position == 1:
                recovered = (anchor is not None) and (r_vals[i] >= anchor)
                if recovered or force_close:
                    exits_long.iloc[i] = True
                    position = 0
                    anchor = None
                    bars_held = 0
            else:
                recovered = (anchor is not None) and (r_vals[i] <= anchor)
                if recovered or force_close:
                    exits_short.iloc[i] = True
                    position = 0
                    anchor = None
                    bars_held = 0
            continue

        if i == 0:
            continue

        if cheap_vals[i]:
            entries_long.iloc[i] = True
            position = 1
            anchor = r_vals[i - 1]
            bars_held = 0
        elif expensive_vals[i]:
            entries_short.iloc[i] = True
            position = -1
            anchor = r_vals[i - 1]
            bars_held = 0

    return entries_long, exits_long, entries_short, exits_short