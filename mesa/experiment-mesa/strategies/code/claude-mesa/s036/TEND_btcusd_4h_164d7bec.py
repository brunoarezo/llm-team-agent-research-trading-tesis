import pandas as pd
import numpy as np

PARAM_SPACE = {
    "w": (16, 64, "int"),
    "k": (0.1, 2.5, "float"),
    "nh": (2, 4, "int"),
    "hold": (4, 32, "int"),
}

_HOUR_ORDER = [16, 12, 20, 8, 4, 0]


def _sets_from_nh(nh):
    nh_i = int(round(nh))
    nh_i = max(2, min(4, nh_i))
    s_set = set(_HOUR_ORDER[:nh_i])
    c_set = set(_HOUR_ORDER[nh_i:])
    return s_set, c_set


def _masks(df, nh):
    s_set, c_set = _sets_from_nh(nh)
    hours = pd.Series(df.index.hour, index=df.index)
    weekday = pd.Series(df.index.weekday, index=df.index)
    weekday_ok = weekday < 5
    l_mask = hours.isin(s_set) & weekday_ok
    m_mask = hours.isin(c_set) & weekday_ok
    return l_mask, m_mask


def _z_series(retlog, mask, w):
    w_i = int(round(w))
    # Sub-serie en orden cronologico que contiene solo las barras del conjunto.
    sub = retlog[mask]
    r_sub = sub.rolling(window=w_i, min_periods=w_i).sum()
    s_sub = sub.rolling(window=3 * w_i, min_periods=3 * w_i).std(ddof=1)
    s_sub = s_sub.replace(0.0, np.nan)
    z_sub = r_sub / (s_sub * np.sqrt(w_i))

    # Se reindexa a la serie completa y se propaga hacia delante: el valor
    # solo "existe" desde el momento en que se calculo (no antes), y se
    # mantiene vigente hasta la siguiente actualizacion del conjunto.
    idx = retlog.index
    r_full = r_sub.reindex(idx).ffill()
    s_full = s_sub.reindex(idx).ffill()
    z_full = z_sub.reindex(idx).ffill()
    return r_full, s_full, z_full


def indicators(df, w, k, nh, hold):
    close = df["close"]
    retlog = np.log(close / close.shift(1))

    l_mask, m_mask = _masks(df, nh)

    r_L, s_L, z_L = _z_series(retlog, l_mask, w)
    r_M, s_M, z_M = _z_series(retlog, m_mask, w)

    z_diff = z_L - z_M

    out = pd.DataFrame(index=df.index)
    out["retlog"] = retlog
    out["r_L"] = r_L
    out["s_L"] = s_L
    out["z_L"] = z_L
    out["r_M"] = r_M
    out["s_M"] = s_M
    out["z_M"] = z_M
    out["z_diff"] = z_diff
    out["in_L"] = l_mask
    out["in_M"] = m_mask
    return out


def generate_signals(df, w, k, nh, hold):
    ind = indicators(df, w, k, nh, hold)

    hold_i = int(round(hold))
    hours = df.index.hour

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    z_L_arr = ind["z_L"].to_numpy()
    z_diff_arr = ind["z_diff"].to_numpy()
    in_L_arr = ind["in_L"].to_numpy()
    hours_arr = np.asarray(hours)

    in_position = False
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            diff_i = z_diff_arr[i]
            should_exit = False
            if bars_held >= hold_i:
                should_exit = True
            elif not np.isnan(diff_i) and diff_i < 0:
                should_exit = True

            if should_exit:
                exit_idx = i
                if hours_arr[exit_idx] == 0 and exit_idx + 1 < n:
                    exit_idx = exit_idx + 1
                exits[exit_idx] = True
                in_position = False
                bars_held = 0
                continue

        if not in_position:
            diff_i = z_diff_arr[i]
            zL_i = z_L_arr[i]
            cond = (
                bool(in_L_arr[i])
                and not np.isnan(diff_i)
                and diff_i > k
                and not np.isnan(zL_i)
                and zL_i > 0
                and hours_arr[i] != 0
            )
            if cond:
                entries[i] = True
                in_position = True
                bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits