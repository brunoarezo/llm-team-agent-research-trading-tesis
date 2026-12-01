import math
import numpy as np
import pandas as pd

# Ventana fija de semivarianza realizada (no es parametro libre: ver razonamiento de la idea).
N_WIN = 16

PARAM_SPACE = {
    "thr_q": (0.3, 3.0, "float"),
    "exit_q": (-1.5, 1.5, "float"),
    "hold_max": (6, 40, "int"),
}


def _sd_dn(x):
    neg = x[x < 0]
    if neg.size == 0:
        return np.nan
    return math.sqrt(np.mean(neg * neg))


def _sd_up(x):
    pos = x[x > 0]
    if pos.size == 0:
        return np.nan
    return math.sqrt(np.mean(pos * pos))


def _compute_core(df):
    close = df["close"]
    log_ret = np.log(close / close.shift(1))

    sd_dn = log_ret.rolling(N_WIN, min_periods=N_WIN).apply(_sd_dn, raw=True)
    sd_up = log_ret.rolling(N_WIN, min_periods=N_WIN).apply(_sd_up, raw=True)
    sum_win = log_ret.rolling(N_WIN, min_periods=N_WIN).sum()

    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = sd_dn / sd_up
        log_ratio = np.log(ratio)

    scale = math.sqrt(2.0 / N_WIN)
    q_stat = log_ratio / scale

    # Guarda numerica: si sd_dn o sd_up no existen (ventana sin bajadas o sin subidas),
    # el cociente es indefinido y Q queda NaN -> la barra no cualifica.
    valid = sd_dn.notna() & sd_up.notna() & (sd_up > 0) & np.isfinite(q_stat)
    q_stat = q_stat.where(valid)

    return log_ret, sd_dn, sd_up, sum_win, q_stat


def indicators(df, thr_q, exit_q, hold_max):
    log_ret, sd_dn, sd_up, sum_win, q_stat = _compute_core(df)

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["sd_dn"] = sd_dn
    out["sd_up"] = sd_up
    out["sum_win"] = sum_win
    out["q_stat"] = q_stat
    out["thr_q"] = thr_q
    out["exit_q"] = exit_q
    out["hold_max"] = hold_max
    return out


def generate_signals(df, thr_q, exit_q, hold_max):
    _, _, _, sum_win, q_stat = _compute_core(df)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    q_vals = q_stat.to_numpy()
    sum_vals = sum_win.to_numpy()

    in_position = False
    bars_held = 0

    for i in range(n):
        q_i = q_vals[i]
        s_i = sum_vals[i]
        q_ok = not math.isnan(q_i)

        if in_position:
            bars_held += 1
            should_exit = (q_ok and q_i <= exit_q) or (bars_held >= hold_max)
            if should_exit:
                exits[i] = True
                in_position = False
                bars_held = 0
        else:
            if q_ok and q_i >= thr_q and (not math.isnan(s_i)) and s_i < 0:
                entries[i] = True
                in_position = True
                bars_held = 0

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s