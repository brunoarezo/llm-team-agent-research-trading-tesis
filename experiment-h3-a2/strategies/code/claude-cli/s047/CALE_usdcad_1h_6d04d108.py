import pandas as pd
import numpy as np

PARAM_SPACE = {
    "h_entrada": (0, 23, "int"),
    "n_look": (3, 20, "int"),
    "hold_bars": (3, 40, "int"),
    "tp_sd": (0.5, 4.0, "float"),
}


def indicators(df, h_entrada, n_look, hold_bars, tp_sd):
    close = df["close"]

    is_monday = df.index.weekday == 0
    is_friday = df.index.weekday == 4
    hour = df.index.hour

    # Retorno de las últimas n_look barras hasta el cierre del viernes,
    # calculado solo con datos ya cerrados (shift(1) evita usar la barra actual).
    ret_n = close.pct_change(n_look)
    ret_n_prev = ret_n.shift(1)

    # Se propaga (ffill) el último retorno calculado en una barra de viernes,
    # de modo que al llegar la primera barra del lunes ya se conoce el dato,
    # sin usar información futura (todo viene de barras pasadas).
    friday_ret = ret_n_prev.where(is_friday)
    friday_ret_ffill = friday_ret.ffill()

    is_monday_entry_hour = is_monday & (hour == h_entrada)

    # Volatilidad reciente (100 barras) para el take-profit dinámico, usando
    # solo información hasta la barra anterior.
    rolling_std = close.pct_change().rolling(100).std().shift(1)

    out = pd.DataFrame(index=df.index)
    out["friday_ret_ffill"] = friday_ret_ffill
    out["is_monday_entry_hour"] = is_monday_entry_hour.astype(float)
    out["rolling_std"] = rolling_std
    out["tp_threshold"] = tp_sd * rolling_std
    return out


def generate_signals(df, h_entrada, n_look, hold_bars, tp_sd):
    ind = indicators(df, h_entrada, n_look, hold_bars, tp_sd)
    close = df["close"]
    n = len(df)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    weak_friday_close = ind["friday_ret_ffill"] < 0
    monday_hour = ind["is_monday_entry_hour"] > 0.5

    entry_candidates = monday_hour & weak_friday_close & ind["friday_ret_ffill"].notna()

    # Solo se toma la primera barra del lunes con la hora objetivo dentro de
    # cada semana (evita entradas repetidas si hay barras duplicadas de hora).
    week_id = df.index.to_period("W")
    already_entered_week = set()

    entry_idx_positions = np.where(entry_candidates.values)[0]

    position_open = False
    entry_pos = -1

    idx_array = df.index

    for pos in range(n):
        if position_open:
            bars_since_entry = pos - entry_pos
            cum_ret = close.iloc[pos] / close.iloc[entry_pos] - 1.0
            tp_thr = ind["tp_threshold"].iloc[pos]
            tp_hit = (not np.isnan(tp_thr)) and (cum_ret > tp_thr)
            time_hit = bars_since_entry >= hold_bars
            if tp_hit or time_hit:
                exits.iloc[pos] = True
                position_open = False
                entry_pos = -1
            continue

        if entry_candidates.iloc[pos]:
            wk = week_id[pos]
            if wk not in already_entered_week:
                entries.iloc[pos] = True
                already_entered_week.add(wk)
                position_open = True
                entry_pos = pos

    return entries, exits