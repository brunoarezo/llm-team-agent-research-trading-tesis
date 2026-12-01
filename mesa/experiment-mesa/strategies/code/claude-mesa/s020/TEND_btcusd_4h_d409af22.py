import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_days": (2, 8, "int"),
    "thr_pct": (0.3, 2.0, "float"),
    "hold_days": (1, 4, "int"),
}

BARS_PER_DAY = 6  # velas de 4h por dia


def indicators(df, n_days, thr_pct, hold_days):
    n_bars = int(n_days) * BARS_PER_DAY

    close = df["close"]
    low = df["low"]

    # Nivel rodante: maximo de cierres de las n_bars barras ANTERIORES a t
    # (no incluye la barra actual) -> se shiftea 1 barra el rolling.
    lvl = close.rolling(n_bars, min_periods=n_bars).max().shift(1)

    # Umbral de conquista con colchon
    lvl_thr = lvl * (1.0 + thr_pct / 100.0)

    # Condicion de conquista fresca
    conquered_now = close >= lvl_thr
    conquered_prev = close.shift(1) >= lvl.shift(1) * (1.0 + thr_pct / 100.0)

    # Minimo movil de 3 barras (ventana fija, no parametrizada)
    roll_min_low3 = low.rolling(3, min_periods=3).min()

    # Hora del broker (si el indice tiene info horaria)
    try:
        hour = df.index.hour
        hour = pd.Series(hour, index=df.index)
    except Exception:
        hour = pd.Series(0, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["lvl"] = lvl
    out["lvl_thr"] = lvl_thr
    out["conquered_now"] = conquered_now.astype(float)
    out["conquered_prev"] = conquered_prev.astype(float)
    out["roll_min_low3"] = roll_min_low3
    out["hour"] = hour.astype(float)
    out["n_bars"] = n_bars
    out["hold_bars"] = int(hold_days) * BARS_PER_DAY

    return out


def generate_signals(df, n_days, thr_pct, hold_days):
    ind = indicators(df, n_days, thr_pct, hold_days)

    close = df["close"]
    n = len(df)

    lvl = ind["lvl"]
    lvl_thr = ind["lvl_thr"]
    roll_min_low3 = ind["roll_min_low3"]
    hour = ind["hour"]

    hold_bars = int(hold_days) * BARS_PER_DAY

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.values
    lvl_vals = lvl.values
    lvl_thr_vals = lvl_thr.values
    roll_min_vals = roll_min_low3.values
    hour_vals = hour.values

    valid = ~np.isnan(lvl_vals) & ~np.isnan(lvl_thr_vals)

    # conquista fresca: close_t >= lvl_thr_t  y  close_{t-1} < lvl_thr_{t-1}
    conquer_now = np.zeros(n, dtype=bool)
    conquer_now[valid] = close_vals[valid] >= lvl_thr_vals[valid]

    prev_below = np.zeros(n, dtype=bool)
    # close de la barra anterior estaba por debajo de SU PROPIO lvl (umbral con colchon)
    prev_valid = np.zeros(n, dtype=bool)
    prev_valid[1:] = valid[:-1]
    prev_below[1:] = (~np.isnan(close_vals[:-1])) & (~np.isnan(lvl_thr_vals[:-1])) & \
                      (close_vals[:-1] < lvl_thr_vals[:-1])

    fresh_conquest = conquer_now & prev_below & prev_valid

    # No entrar en la barra de hora 0
    not_hour0 = hour_vals != 0

    in_position = False
    entry_idx = -1
    entry_lvl = np.nan

    for t in range(n):
        if not in_position:
            if fresh_conquest[t] and not_hour0[t]:
                entries.iat[t] = True
                in_position = True
                entry_idx = t
                entry_lvl = lvl_vals[t]
        else:
            bars_held = t - entry_idx

            cond_a = bars_held >= hold_bars
            cond_b = (not np.isnan(roll_min_vals[t])) and (close_vals[t] < roll_min_vals[t])
            cond_c = (not np.isnan(entry_lvl)) and (close_vals[t] < entry_lvl)

            should_exit = cond_a or cond_b or cond_c

            if should_exit:
                if hour_vals[t] == 0:
                    # posponer la salida al cierre de la siguiente barra (04:00)
                    if t + 1 < n:
                        exits.iat[t + 1] = True
                        in_position = False
                        entry_idx = -1
                        entry_lvl = np.nan
                    else:
                        exits.iat[t] = True
                        in_position = False
                        entry_idx = -1
                        entry_lvl = np.nan
                else:
                    exits.iat[t] = True
                    in_position = False
                    entry_idx = -1
                    entry_lvl = np.nan

    return entries, exits