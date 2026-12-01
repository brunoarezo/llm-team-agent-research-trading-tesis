import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "h": (2, 8, "int"),
    "g": (40, 220, "int"),
    "s": (50, 280, "int"),
}


def _session_id(df):
    # Una sesion = un dia calendario (fecha), construida solo con info pasada/presente.
    return pd.Series(df.index.date, index=df.index)


def _first_tradeable_mask(df):
    # Primera barra de la sesion cuya hora de broker sea >= 16 (excluye premercado hora 14).
    sess = _session_id(df)
    hours = pd.Series(df.index.hour, index=df.index)
    eligible = hours >= 16
    # Para cada sesion, marcar solo la primera barra elegible.
    first_mask = eligible & (~eligible.shift(1, fill_value=False) | (sess != sess.shift(1)))
    # Asegurar que sea realmente la primera elegible de la sesion (no una elegible repetida tras otra elegible).
    is_first_elig_in_sess = eligible & (sess != sess.where(eligible).groupby(sess).transform(lambda x: x.ffill().shift(1)).notna().replace({True: True}))
    # Simplificacion robusta: usar cumcount sobre barras elegibles dentro de cada sesion.
    elig_cumcount = eligible.groupby(sess).cumsum()
    first_elig = eligible & (elig_cumcount == 1)
    return first_elig


def indicators(df, h, g, s):
    sess = _session_id(df)

    prev_sess_low = pd.Series(np.nan, index=df.index)
    # minimo de TODOS los minimos de la sesion anterior, calculado solo con datos ya cerrados.
    session_min = df["low"].groupby(sess).transform("min")
    # el minimo de la sesion anterior es el minimo de la sesion previa a la actual, conocido ya al abrir la sesion actual
    unique_sess = pd.Series(sess.unique())
    sess_to_min = df.groupby(sess)["low"].min()
    sess_order = list(sess_to_min.index)
    prev_min_map = {}
    for i in range(1, len(sess_order)):
        prev_min_map[sess_order[i]] = sess_to_min.iloc[i - 1]
    prev_sess_low = sess.map(prev_min_map).astype(float)
    prev_sess_low.index = df.index

    first_elig_mask = _first_tradeable_mask(df)

    gap_frac = (prev_sess_low - df["open"]) / df["open"]
    open_below_prev_low = df["open"] < prev_sess_low
    gap_ok = gap_frac.abs() <= 0.10

    entry_signal_raw = first_elig_mask & open_below_prev_low & gap_ok

    out = pd.DataFrame(index=df.index)
    out["prev_sess_low"] = prev_sess_low
    out["is_first_tradeable_bar"] = first_elig_mask.astype(float)
    out["gap_frac"] = gap_frac
    out["entry_condition"] = entry_signal_raw.astype(float)
    out["h"] = float(h)
    out["g_bps"] = float(g)
    out["s_bps"] = float(s)
    return out


def generate_signals(df, h, g, s):
    ind = indicators(df, h, g, s)
    entry_condition = ind["entry_condition"].astype(bool)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close = df["close"].to_numpy()
    cond = entry_condition.to_numpy()

    in_position = False
    entry_price = np.nan
    bars_in_trade = 0
    entry_idx_pos = -1

    g_frac = g / 10000.0
    s_frac = s / 10000.0

    for i in range(n):
        if not in_position:
            if cond[i]:
                entries.iat[i] = True
                in_position = True
                entry_price = close[i]
                bars_in_trade = 0
                entry_idx_pos = i
        else:
            bars_in_trade += 1
            c = close[i]
            hit_target = c >= entry_price * (1.0 + g_frac)
            hit_stop = c <= entry_price * (1.0 - s_frac)
            hit_time = bars_in_trade >= h
            if hit_target or hit_stop or hit_time:
                exits.iat[i] = True
                in_position = False
                entry_price = np.nan
                bars_in_trade = 0
                entry_idx_pos = -1

    return entries, exits