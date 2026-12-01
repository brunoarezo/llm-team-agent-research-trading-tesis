import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "vol_n": (10, 60, "int"),
    "d_in": (1.0, 3.0, "float"),
    "entrada_max": (1, 8, "int"),
    "hold_max": (2, 12, "int"),
}

# Sesión de contado estadounidense (hora del índice de los datos).
_OPEN_HOUR, _OPEN_MIN = 9, 30
_CLOSE_HOUR, _CLOSE_MIN = 16, 0


def _session_mask(idx):
    minutos = idx.hour * 60 + idx.minute
    ini = _OPEN_HOUR * 60 + _OPEN_MIN
    fin = _CLOSE_HOUR * 60 + _CLOSE_MIN
    return (minutos >= ini) & (minutos <= fin)


def indicators(df_a, df_b, vol_n, d_in, entrada_max, hold_max):
    idx = df_a.index
    in_session = _session_mask(idx)
    day = idx.normalize()

    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    base = pd.DataFrame({"day": day, "log_a": log_a, "log_b": log_b}, index=idx)
    sess = base.loc[in_session].copy()

    sess["bar_n"] = sess.groupby("day").cumcount()
    open_a = sess.groupby("day")["log_a"].transform("first")
    open_b = sess.groupby("day")["log_b"].transform("first")

    # Desacople acumulado desde la apertura de la sesión de contado.
    sess["d"] = (sess["log_a"] - open_a) - (sess["log_b"] - open_b)
    sess["d_std"] = sess["d"].rolling(vol_n, min_periods=vol_n).std(ddof=0)
    sess["dz"] = sess["d"] / sess["d_std"]

    out = pd.DataFrame(index=idx)
    out["d"] = sess["d"].reindex(idx)
    out["d_std"] = sess["d_std"].reindex(idx)
    out["dz"] = sess["dz"].reindex(idx)
    out["bar_n"] = sess["bar_n"].reindex(idx)
    out["in_session"] = in_session
    return out


def generate_signals(df_a, df_b, vol_n, d_in, entrada_max, hold_max):
    ind = indicators(df_a, df_b, vol_n, d_in, entrada_max, hold_max)
    idx = df_a.index
    n = len(idx)

    dz = ind["dz"].to_numpy()
    bar_n = ind["bar_n"].to_numpy()
    in_session = ind["in_session"].to_numpy()
    day = idx.normalize()

    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    position = 0  # 0 plano, 1 largo spread (compra ndx / vende sp500), -1 corto spread
    entry_bar_idx = -1
    signaled_today = False
    current_day = None

    for i in range(n):
        d_i = day[i]
        if d_i != current_day:
            current_day = d_i
            signaled_today = False

        if not in_session[i]:
            continue

        if i == n - 1:
            is_last_session_bar = True
        else:
            is_last_session_bar = not (in_session[i + 1] and day[i + 1] == current_day)

        z = dz[i]
        valid_z = not math.isnan(z)

        if position != 0:
            bars_held = i - entry_bar_idx
            should_exit = False
            if valid_z:
                if position == 1 and z >= 0.0:
                    should_exit = True
                elif position == -1 and z <= 0.0:
                    should_exit = True
            if bars_held >= hold_max:
                should_exit = True
            if is_last_session_bar:
                should_exit = True

            if should_exit:
                if position == 1:
                    exits_long[i] = True
                else:
                    exits_short[i] = True
                position = 0
                entry_bar_idx = -1
            continue

        if (not signaled_today) and (not is_last_session_bar) and valid_z:
            bn = bar_n[i]
            if not math.isnan(bn) and bn < entrada_max:
                if z < -d_in:
                    entries_long[i] = True
                    position = 1
                    entry_bar_idx = i
                    signaled_today = True
                elif z > d_in:
                    entries_short[i] = True
                    position = -1
                    entry_bar_idx = i
                    signaled_today = True

    return (
        pd.Series(entries_long, index=idx),
        pd.Series(exits_long, index=idx),
        pd.Series(entries_short, index=idx),
        pd.Series(exits_short, index=idx),
    )