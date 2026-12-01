import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_n": (10, 60, "int"),
    "k_shock": (1.0, 4.0, "float"),
    "k_vol": (1.1, 3.0, "float"),
    "recup": (0.2, 0.9, "float"),
    "hold_max": (3, 30, "int"),
}


def _hourly_baseline(vol, n):
    """Mediana movil del volumen de tics, calculada solo con barras PASADAS
    de la misma hora del dia (evita mezclar horas de distinta liquidez y
    evita usar la propia barra actual en su norma)."""
    hours = vol.index.hour
    frame = pd.DataFrame({"vol": vol.values, "hour": hours}, index=vol.index)
    baseline = pd.Series(np.nan, index=vol.index)
    min_p = max(3, n // 3)
    for h in frame["hour"].unique():
        mask = (frame["hour"] == h).values
        sub = frame.loc[mask, "vol"]
        med = sub.shift(1).rolling(n, min_periods=min_p).median()
        baseline.loc[sub.index] = med.values
    return baseline


def _build(df_a, df_b, vol_n, k_shock, k_vol, recup, hold_max):
    idx = df_a.index.intersection(df_b.index)
    a = df_a.loc[idx]
    b = df_b.loc[idx]

    r = np.log(a["close"]) - np.log(b["close"])
    dr = r.diff()
    sd = dr.rolling(vol_n, min_periods=max(5, vol_n // 2)).std()

    ret_a = np.log(a["close"]).diff()
    ret_b = np.log(b["close"]).diff()

    vol_a = a["volume"]
    vol_b = b["volume"]
    med_vol_a = _hourly_baseline(vol_a, vol_n)
    med_vol_b = _hourly_baseline(vol_b, vol_n)

    ratio_vol_a = vol_a / med_vol_a.replace(0, np.nan)
    ratio_vol_b = vol_b / med_vol_b.replace(0, np.nan)

    moved_leg_is_a = ret_a.abs() >= ret_b.abs()
    vol_ratio_moved = ratio_vol_a.where(moved_leg_is_a, ratio_vol_b)
    vol_ratio_other = ratio_vol_b.where(moved_leg_is_a, ratio_vol_a)

    # huella de impacto de UN solo lado: la pata que mas se movio tuvo
    # actividad anomala, la otra pata no.
    asym = (vol_ratio_moved > k_vol) & (vol_ratio_other <= k_vol)

    # solapamiento Londres-Nueva York (horario de maxima profundidad)
    session = pd.Series(idx.hour, index=idx).isin([12, 13, 14, 15])

    valid_sd = sd > 0

    raw_long = (dr <= -k_shock * sd) & valid_sd & asym & session
    raw_short = (dr >= k_shock * sd) & valid_sd & asym & session
    raw_long = raw_long.fillna(False)
    raw_short = raw_short.fillna(False)

    out = pd.DataFrame(index=idx)
    out["r"] = r
    out["dr"] = dr
    out["sd"] = sd
    out["shock_ratio"] = dr / sd
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["vol_a"] = vol_a
    out["vol_b"] = vol_b
    out["med_vol_a"] = med_vol_a
    out["med_vol_b"] = med_vol_b
    out["ratio_vol_a"] = ratio_vol_a
    out["ratio_vol_b"] = ratio_vol_b
    out["moved_leg_is_a"] = moved_leg_is_a
    out["vol_ratio_moved"] = vol_ratio_moved
    out["vol_ratio_other"] = vol_ratio_other
    out["asym"] = asym
    out["session"] = session
    out["raw_long"] = raw_long
    out["raw_short"] = raw_short
    return out


def indicators(df_a, df_b, vol_n, k_shock, k_vol, recup, hold_max):
    return _build(df_a, df_b, vol_n, k_shock, k_vol, recup, hold_max)


def generate_signals(df_a, df_b, vol_n, k_shock, k_vol, recup, hold_max):
    ind = _build(df_a, df_b, vol_n, k_shock, k_vol, recup, hold_max)
    idx = ind.index
    n = len(idx)

    r = ind["r"].values
    dr = ind["dr"].values
    raw_long = ind["raw_long"].values
    raw_short = ind["raw_short"].values

    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    state = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    entry_bar = -1
    entry_r = 0.0
    entry_shock = 0.0

    for i in range(n):
        if state == 0:
            if raw_long[i] and not raw_short[i]:
                entries_long[i] = True
                state = 1
                entry_bar = i
                entry_r = r[i]
                entry_shock = abs(dr[i])
            elif raw_short[i] and not raw_long[i]:
                entries_short[i] = True
                state = -1
                entry_bar = i
                entry_r = r[i]
                entry_shock = abs(dr[i])
        elif state == 1:
            target = entry_r + recup * entry_shock
            if r[i] >= target or (i - entry_bar) >= hold_max:
                exits_long[i] = True
                state = 0
        elif state == -1:
            target = entry_r - recup * entry_shock
            if r[i] <= target or (i - entry_bar) >= hold_max:
                exits_short[i] = True
                state = 0

    entries_long = pd.Series(entries_long, index=idx)
    exits_long = pd.Series(exits_long, index=idx)
    entries_short = pd.Series(entries_short, index=idx)
    exits_short = pd.Series(exits_short, index=idx)

    return entries_long, exits_long, entries_short, exits_short