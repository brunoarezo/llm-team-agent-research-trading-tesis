import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# IDEA: Prima del hueco en Tesla 15min, entrada tras racha de cierres
# descendentes en la barra ancla de las 22:45 (ultima barra de contado),
# filtrada por profundidad relativa al ATR diario, salida N barras despues
# de la apertura de la jornada siguiente (sin cruzar un segundo hueco).
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "racha_r": (1, 5, "int"),
    "caida_atr": (0.02, 0.30, "float"),
    "atr_dias": (15, 100, "int"),
    "salida_barras": (6, 25, "int"),
}

_ANCHOR_TIME = pd.Timestamp("22:45").time()


def _day_structure(df):
    """Codigo de dia por fila (0,1,2,...) y los limites [start,end) de cada
    dia dentro de df, asumiendo df ordenado cronologicamente."""
    dates = df.index.date
    codes, uniques = pd.factorize(dates, sort=False)
    n = len(df)
    if n == 0:
        return codes, uniques, np.array([], dtype=int), np.array([], dtype=int)
    boundaries = np.flatnonzero(np.diff(codes) != 0) + 1
    day_start = np.concatenate(([0], boundaries))
    day_end = np.concatenate((boundaries, [n]))
    return codes, uniques, day_start, day_end


def _daily_range(df):
    """Rango diario (high-low) por fecha, indexado por date, orden ascendente."""
    dates = df.index.date
    g = df.groupby(dates)
    day_high = g["high"].max()
    day_low = g["low"].min()
    return day_high - day_low


def _anchor_close(df):
    """Cierre de la barra de las 22:45 (ancla de reloj), Series indexada por
    timestamp real, orden cronologico ascendente."""
    is_anchor = df.index.time == _ANCHOR_TIME
    return df["close"][is_anchor]


def _streak_and_depth(anchor_close, day_range, racha_r, caida_atr, atr_dias):
    """Devuelve (cond1, cond2, drop, atr_for_c, run_len) todo indexado como
    'c' = Series de cierres ancla indexada por fecha (date), orden ascendente."""
    c = pd.Series(anchor_close.to_numpy(), index=pd.Index(anchor_close.index.date))

    atr_raw = day_range.shift(1).rolling(atr_dias, min_periods=atr_dias).mean()
    atr_for_c = atr_raw.reindex(c.index)

    cond1 = pd.Series(True, index=c.index)
    for i in range(1, racha_r + 1):
        cond1 = cond1 & (c.shift(i - 1) < c.shift(i))
    cond1 = cond1 & (c.shift(racha_r) > c.shift(racha_r + 1))

    drop = c.shift(racha_r) - c
    cond2 = drop >= (caida_atr * atr_for_c)

    neg = c.diff() < 0
    groups = (~neg).cumsum()
    run_len = neg.groupby(groups).cumcount() + 1
    run_len = run_len.where(neg, 0).astype(float)

    return cond1, cond2, drop, atr_for_c, run_len, c


def indicators(df, racha_r, caida_atr, atr_dias, salida_barras):
    anchor_close = _anchor_close(df)
    day_range = _daily_range(df)

    out = pd.DataFrame(
        index=df.index,
        columns=["anchor_close", "atr_diario", "streak_len", "drop_racha", "drop_sobre_atr"],
        dtype=float,
    )

    if anchor_close.empty:
        return out

    cond1, cond2, drop, atr_for_c, run_len, c = _streak_and_depth(
        anchor_close, day_range, racha_r, caida_atr, atr_dias
    )

    ratio = drop / atr_for_c

    out.loc[anchor_close.index, "anchor_close"] = anchor_close.to_numpy()
    out.loc[anchor_close.index, "atr_diario"] = atr_for_c.to_numpy()
    out.loc[anchor_close.index, "streak_len"] = run_len.to_numpy()
    out.loc[anchor_close.index, "drop_racha"] = drop.to_numpy()
    out.loc[anchor_close.index, "drop_sobre_atr"] = ratio.to_numpy()

    return out


def generate_signals(df, racha_r, caida_atr, atr_dias, salida_barras):
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    anchor_close = _anchor_close(df)
    if anchor_close.empty:
        return entries, exits

    day_range = _daily_range(df)
    cond1, cond2, drop, atr_for_c, run_len, c = _streak_and_depth(
        anchor_close, day_range, racha_r, caida_atr, atr_dias
    )

    entry_mask = (cond1 & cond2 & drop.notna() & atr_for_c.notna()).fillna(False)
    entry_mask_arr = entry_mask.to_numpy()

    # Timestamps candidatos a entrada, en el mismo orden ascendente que
    # anchor_close (coincide con el orden de 'c').
    entry_timestamps = anchor_close.index[entry_mask_arr]

    if len(entry_timestamps) == 0:
        return entries, exits

    codes, uniques, day_start, day_end = _day_structure(df)
    date_to_code = {d: i for i, d in enumerate(uniques)}
    n_days = len(day_start)

    candidates = []
    for ts in entry_timestamps:
        d = ts.date()
        code = date_to_code.get(d)
        if code is None:
            continue
        next_code = code + 1
        if next_code >= n_days:
            continue  # no hay jornada siguiente con datos
        start, end = day_start[next_code], day_end[next_code]
        length = end - start
        if length <= 0:
            continue
        offset = min(salida_barras - 1, length - 1)
        exit_pos = start + offset
        exit_ts = df.index[exit_pos]
        candidates.append((ts, exit_ts))

    # Una posicion a la vez, como maximo una entrada por dia: se descarta
    # cualquier entrada candidata que ocurra mientras la posicion previa
    # todavia esta abierta.
    last_exit = None
    for ts, exit_ts in candidates:
        if last_exit is None or ts > last_exit:
            entries.loc[ts] = True
            exits.loc[exit_ts] = True
            last_exit = exit_ts

    return entries, exits