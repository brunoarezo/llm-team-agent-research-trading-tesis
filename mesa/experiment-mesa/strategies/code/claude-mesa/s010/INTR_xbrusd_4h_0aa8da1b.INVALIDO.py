import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "k_sigma": (0.0, 1.0, "float"),
    "cap_sigma": (1.5, 3.0, "float"),
    "w_sigma": (20, 90, "int"),
}


def _session_blocks(df):
    hour = df.index.hour
    day = df.index.normalize()
    return hour, day


def indicators(df, k_sigma, cap_sigma, w_sigma):
    hour, day = _session_blocks(df)

    is_h4 = pd.Series(hour == 4, index=df.index)
    is_h16 = pd.Series(hour == 16, index=df.index)
    is_h20 = pd.Series(hour == 20, index=df.index)

    # r1 por barra de 04:00 (valor materializado solo en esas barras)
    r1_bar = (df["close"] / df["open"] - 1.0).where(is_h4)

    # Serie diaria de r1, indexada por dia de broker
    day_series = pd.Series(day, index=df.index)
    r1_by_day = r1_bar.groupby(day_series).first()

    # s(d): desviacion estandar muestral de r1 sobre w_sigma dias anteriores a d, sin incluir d
    s_by_day = r1_by_day.shift(1).rolling(window=w_sigma, min_periods=w_sigma).std(ddof=1)

    # Mapear r1_by_day y s_by_day de vuelta a cada barra segun su dia
    r1_full = day_series.map(r1_by_day)
    s_full = day_series.map(s_by_day)

    out = pd.DataFrame(index=df.index)
    out["r1"] = r1_full
    out["s_sigma"] = s_full
    out["is_h4"] = is_h4
    out["is_h16"] = is_h16
    out["is_h20"] = is_h20
    out["threshold_low"] = k_sigma * s_full
    out["threshold_high"] = cap_sigma * s_full
    return out


def generate_signals(df, k_sigma, cap_sigma, w_sigma):
    ind = indicators(df, k_sigma, cap_sigma, w_sigma)
    hour, day = _session_blocks(df)
    day_series = pd.Series(day, index=df.index)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    is_h16 = ind["is_h16"]
    is_h20 = ind["is_h20"]

    r1 = ind["r1"]
    s_sigma = ind["s_sigma"]

    valid = r1.notna() & s_sigma.notna() & (s_sigma > 0.0)
    cond_low = r1 > (k_sigma * s_sigma)
    cond_high = r1 < (cap_sigma * s_sigma)

    entry_mask = is_h16 & valid & cond_low & cond_high
    entries = entries | entry_mask.fillna(False)

    # Determinar, para cada dia, si existe barra de 16:00 operable (ya exigido en entry_mask)
    # y si existe barra de 20:00 ese mismo dia; si no, salir en el close de la propia 16:00.
    h20_days = set(day[is_h20.to_numpy()].unique().tolist())

    entry_days = day[entries.to_numpy()]
    unique_entry_days = pd.Index(entry_days).unique()

    for d in unique_entry_days:
        day_mask = (day_series == d)
        if d in h20_days:
            exit_candidates = day_mask & is_h20
        else:
            exit_candidates = day_mask & is_h16
        idx = df.index[exit_candidates.to_numpy()]
        if len(idx) > 0:
            exits.loc[idx[0]] = True

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits