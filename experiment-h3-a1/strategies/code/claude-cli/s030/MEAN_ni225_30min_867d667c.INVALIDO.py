import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "k_umbral": (0.2, 1.2, "float"),
    "M_sesiones": (20, 120, "int"),
    "H_barras": (4, 16, "int"),
    "atr_periodo": (20, 80, "int"),
    "atr_mult": (0.5, 2.5, "float"),
}


def _session_id(df):
    idx = pd.Series(df.index, index=df.index)
    return idx.dt.floor("D")


def _first_bar_mask(df):
    sess = _session_id(df)
    return sess.ne(sess.shift(1))


def indicators(df, k_umbral, M_sesiones, H_barras, atr_periodo, atr_mult):
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]

    is_first = _first_bar_mask(df)

    prev_bar_close = close.shift(1)
    raw_gap = open_ / prev_bar_close - 1.0

    gap_only = raw_gap.where(is_first)
    gap_sessions = gap_only.dropna()

    min_p = max(5, M_sesiones // 4)
    gap_std_sessions = gap_sessions.rolling(M_sesiones, min_periods=min_p).std().shift(1)
    gap_std = gap_std_sessions.reindex(df.index)

    gap_norm = raw_gap / gap_std

    tr = pd.concat(
        [
            (high - low),
            (high - prev_bar_close).abs(),
            (low - prev_bar_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_periodo, min_periods=atr_periodo).mean()

    rango = (high - low).replace(0, np.nan)
    pos_en_rango = (close - low) / rango

    out = pd.DataFrame(index=df.index)
    out["is_first_bar"] = is_first.astype(float)
    out["gap_raw"] = raw_gap
    out["gap_std"] = gap_std
    out["gap_norm"] = gap_norm
    out["pos_en_rango"] = pos_en_rango
    out["atr"] = atr
    return out


def generate_signals(df, k_umbral, M_sesiones, H_barras, atr_periodo, atr_mult):
    ind = indicators(df, k_umbral, M_sesiones, H_barras, atr_periodo, atr_mult)

    open_ = df["open"]
    close = df["close"]

    is_first = ind["is_first_bar"] > 0.5
    gap_norm = ind["gap_norm"]
    pos_en_rango = ind["pos_en_rango"]

    absorcion = (close > open_) | (pos_en_rango >= 0.5)

    entries_raw = (is_first & (gap_norm < -k_umbral) & absorcion).fillna(False)

    prev_session_close_ref = close.shift(1).where(is_first).ffill()

    atr_vals = ind["atr"].values
    close_vals = close.values
    entries_vals = entries_raw.values
    ref_close_vals = prev_session_close_ref.values

    n = len(df)
    exits = np.zeros(n, dtype=bool)
    entries_final = np.zeros(n, dtype=bool)

    in_position = False
    cur_stop = np.nan
    cur_ref_close = np.nan
    cur_bars = -1

    for i in range(n):
        if in_position:
            cur_bars += 1
            hit_stop = close_vals[i] < cur_stop
            hit_time = cur_bars >= H_barras
            hit_gap_closed = (not np.isnan(cur_ref_close)) and close_vals[i] >= cur_ref_close
            if hit_stop or hit_time or hit_gap_closed:
                exits[i] = True
                in_position = False

        if (not in_position) and entries_vals[i]:
            in_position = True
            entries_final[i] = True
            cur_bars = 0
            cur_ref_close = ref_close_vals[i]
            a = atr_vals[i]
            cur_stop = close_vals[i] - atr_mult * a if not np.isnan(a) else -np.inf

    entries = pd.Series(entries_final, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits