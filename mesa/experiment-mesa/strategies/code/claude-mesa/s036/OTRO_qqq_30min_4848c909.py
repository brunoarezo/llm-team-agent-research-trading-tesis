import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "atr_n": (10, 30, "int"),
    "thr_day": (0.5, 2.5, "float"),
    "exp_k": (0.8, 1.6, "float"),
    "hold_max": (1, 2, "int"),
}


def _day_position_info(df):
    """Para cada barra devuelve: posicion dentro de la jornada (0-indexada desde
    la primera barra del dia) y el numero total de barras observadas de esa
    jornada hasta el momento (ambos sin usar informacion futura)."""
    day_id = df.index.normalize()
    day_arr = day_id.values
    n = len(df)
    bar_pos = np.zeros(n, dtype=np.int64)
    pos = 0
    prev_day = None
    for i in range(n):
        d = day_arr[i]
        if prev_day is None or d != prev_day:
            pos = 0
            prev_day = d
        else:
            pos += 1
        bar_pos[i] = pos
    return pd.Series(bar_pos, index=df.index), pd.Series(day_arr, index=df.index)


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, atr_n, thr_day, exp_k, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    bar_pos, day_arr = _day_position_info(df)

    # apertura de la primera barra de la jornada (conocida ya en esa misma barra)
    day_open = df.groupby(day_arr)["open"].transform("first")

    # ATR relativo, usando solo barras ya cerradas antes de la actual
    tr = _true_range(df)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean().shift(1)
    atr_rel = atr / close

    momentum_score = pd.Series(np.nan, index=df.index)
    valid = atr_rel > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        log_ratio = np.log(close / day_open)
    momentum_score[valid] = log_ratio[valid] / atr_rel[valid]

    # recorrido intradia acumulado (solo con barras ya cerradas, incluida la actual)
    day_high_cum = df.groupby(day_arr)["high"].cummax()
    day_low_cum = df.groupby(day_arr)["low"].cummin()
    rec_dia = day_high_cum - day_low_cum

    # recorrido diario COMPLETO de cada jornada ya cerrada (solo conocido tras el
    # cierre de la ultima barra de esa jornada)
    day_high_full = df.groupby(day_arr)["high"].transform("max")
    day_low_full = df.groupby(day_arr)["low"].transform("min")
    day_full_range = day_high_full - day_low_full

    # un valor por jornada, tomado en la ultima barra de cada dia
    is_last_bar_of_day = day_arr.values != np.roll(day_arr.values, -1)
    is_last_bar_of_day[-1] = True
    last_bar_series = pd.Series(is_last_bar_of_day, index=df.index)

    daily_range_at_close = day_full_range.where(last_bar_series)
    daily_range_known = daily_range_at_close.ffill().shift(1)
    med_rec = daily_range_known.rolling(20, min_periods=20).median()

    out = pd.DataFrame(index=df.index)
    out["bar_pos"] = bar_pos
    out["day_open"] = day_open
    out["atr_rel"] = atr_rel
    out["momentum_score"] = momentum_score
    out["rec_dia"] = rec_dia
    out["med_rec"] = med_rec
    out["exp_ratio"] = rec_dia / med_rec
    out["thr_day"] = thr_day
    out["exp_k"] = exp_k
    return out


def generate_signals(df, atr_n, thr_day, exp_k, hold_max):
    ind = indicators(df, atr_n, thr_day, exp_k, hold_max)
    n = len(df)

    bar_pos = ind["bar_pos"].values
    day_arr = df.index.normalize().values

    # numero total de barras de cada jornada (conocido solo al final del dia,
    # pero usado aqui unicamente para identificar, en cada barra, cuantas
    # barras le quedan hasta el final de SU jornada ya observada; se calcula
    # de forma causal comparando con el cambio de dia siguiente)
    day_sizes = pd.Series(day_arr).groupby(day_arr).transform("count").values

    momentum_score = ind["momentum_score"].values
    exp_ratio = ind["exp_ratio"].values

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    entry_day = None

    for i in range(n):
        day_size = day_sizes[i]
        pos_in_day = bar_pos[i]
        bars_left = day_size - 1 - pos_in_day  # barras restantes tras la actual

        if in_position:
            bars_held = i - entry_idx
            is_last_bar_of_day = (day_arr[i] != entry_day) if False else None
            # cierre por fin de jornada: si esta es la ultima barra de la jornada
            # de entrada (bars_left == 0 respecto a su propia jornada)
            same_day_bars_left = day_size - 1 - pos_in_day
            exit_by_day_close = (day_arr[i] == entry_day) and (same_day_bars_left == 0)
            exit_by_hold = bars_held >= hold_max
            if exit_by_day_close or exit_by_hold:
                exits[i] = True
                in_position = False
                entry_idx = -1
                entry_day = None
            continue

        # condicion de entrada: exactamente tres barras restantes hasta el
        # final de la jornada
        if bars_left != 3:
            continue

        m = momentum_score[i]
        e = exp_ratio[i]
        if np.isnan(m) or np.isnan(e):
            continue

        if (m >= thr_day) and (e >= exp_k):
            entries[i] = True
            in_position = True
            entry_idx = i
            entry_day = day_arr[i]

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s