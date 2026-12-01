import numpy as np
import pandas as pd
import math

PARAM_SPACE = {
    "n": (5, 30, "int"),
    "L": (30, 150, "int"),
    "k": (1, 12, "int"),
    "hold": (6, 40, "int"),
}


def _broker_hours(df):
    try:
        hrs = df.index.hour
        return np.asarray(hrs)
    except Exception:
        return np.zeros(len(df), dtype=int)


def indicators(df, n, L, k, hold):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    L_eff = int(max(L, 3 * n))

    # Nivel = maximo de los CIERRES de las barras t-n..t-1 (sin mirar el futuro)
    level = close.shift(1).rolling(window=n, min_periods=n).max()

    # Minimo de cierres de las 3n barras previas a t (para el stop estructural)
    roll_min_3n = close.shift(1).rolling(window=3 * n, min_periods=3 * n).min()

    # ATR(100) clasico, calculado solo con info hasta la barra actual
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr100 = tr.rolling(window=100, min_periods=100).mean()

    # Rango ordinal: cuantos de los L_eff cierres previos (t-L_eff..t-1) son >= Nivel.
    # Nivel(t) es un valor distinto por fila, asi que se recorre con numpy.
    close_shift = close.shift(1).values
    level_v = level.values
    n_bars = len(close_shift)
    rank_count = np.full(n_bars, np.nan)
    for t in range(n_bars):
        if t < L_eff or np.isnan(level_v[t]):
            continue
        window = close_shift[t - L_eff:t]
        if np.isnan(window).any():
            continue
        rank_count[t] = np.sum(window >= level_v[t])

    rank_count = pd.Series(rank_count, index=df.index)
    stop_threshold = roll_min_3n - 0.5 * atr100

    out = pd.DataFrame(
        {
            "level": level,
            "roll_min_3n": roll_min_3n,
            "atr100": atr100,
            "rank_count": rank_count,
            "stop_threshold": stop_threshold,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n, L, k, hold):
    close = df["close"]
    n_bars = len(df)

    ind = indicators(df, n, L, k, hold)
    level_v = ind["level"].values
    rank_v = ind["rank_count"].values
    stop_thr_v = ind["stop_threshold"].values
    close_v = close.values

    hours = _broker_hours(df)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    hold_cap = int(min(hold, 40))

    in_position = False
    entry_idx = -1
    stop_level = np.nan
    hold_target = -1

    i = 0
    while i < n_bars:
        if not in_position:
            lvl = level_v[i]
            rk = rank_v[i]
            if (
                not np.isnan(lvl)
                and not np.isnan(rk)
                and close_v[i] > lvl
                and rk <= k
                and rk > 0
            ):
                exec_i = i if hours[i] != 0 else i + 1
                if exec_i < n_bars:
                    entries.iloc[exec_i] = True
                    in_position = True
                    entry_idx = exec_i
                    thr = stop_thr_v[entry_idx]
                    stop_level = thr if not np.isnan(thr) else -math.inf
                    hold_target = min(entry_idx + hold_cap, n_bars - 1)
                    i = exec_i
            i += 1
            continue
        else:
            if i <= entry_idx:
                i += 1
                continue
            hit_hold = i >= hold_target
            c = close_v[i]
            hit_stop = (not np.isnan(c)) and (not np.isnan(stop_level)) and c < stop_level
            if hit_hold or hit_stop:
                exec_i = i if hours[i] != 0 else i + 1
                if exec_i >= n_bars:
                    exec_i = n_bars - 1
                exits.iloc[exec_i] = True
                in_position = False
                i = exec_i
            i += 1

    if in_position and entry_idx >= 0:
        exits.iloc[n_bars - 1] = True

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits