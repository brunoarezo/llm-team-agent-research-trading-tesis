import numpy as np
import pandas as pd

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "gap_k": (0.3, 3.0, "float"),
    "rev_pos": (0.1, 0.9, "float"),
    "ma_n": (10, 60, "int"),
    "hold_max": (2, 12, "int"),
    "k_stop": (0.5, 4.0, "float"),
}


def _session_first_bar_mask(df):
    # Barra que contiene las 09:00 CET: primera hora del día de contado
    # cuyo indice cambia respecto al dia anterior.
    day = df.index.normalize()
    is_new_day = day != day.shift(1)
    is_new_day.iloc[0] = True
    return is_new_day


def _prev_session_close(df, first_bar_mask):
    # Cierre de la ultima barra de la sesion anterior = close de la barra
    # inmediatamente previa a la primera barra de la sesion actual.
    prev_close = df["close"].shift(1)
    return prev_close.where(first_bar_mask)


def indicators(df, atr_n, gap_k, rev_pos, ma_n, hold_max, k_stop):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    prev_close_all = close.shift(1)
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close_all).abs(),
            (low - prev_close_all).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    atr_rel = atr / close

    first_bar = _session_first_bar_mask(df)
    c_prev = _prev_session_close(df, first_bar).ffill()

    # gap solo tiene sentido en la primera barra de sesion; se propaga
    # (ffill) para poder consultarlo en la barra siguiente sin usar futuro.
    gap_raw = pd.Series(np.nan, index=df.index)
    gap_raw[first_bar] = np.log(open_[first_bar] / c_prev[first_bar])
    gap_raw = gap_raw.ffill()

    atr_rel_at_open = pd.Series(np.nan, index=df.index)
    atr_rel_at_open[first_bar] = atr_rel[first_bar]
    atr_rel_at_open = atr_rel_at_open.ffill()

    g = gap_raw / atr_rel_at_open

    rev_ratio_raw = pd.Series(np.nan, index=df.index)
    span = (high - low)
    rev_ratio_raw[first_bar] = (close[first_bar] - low[first_bar]) / span[first_bar].replace(0, np.nan)
    rev_ratio_first = rev_ratio_raw.copy()
    rev_ratio_ffill = rev_ratio_raw.ffill()

    ma = close.rolling(ma_n, min_periods=ma_n).mean()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_rel"] = atr_rel
    out["first_bar"] = first_bar.astype(int)
    out["c_prev"] = c_prev
    out["gap_norm"] = g
    out["rev_ratio_first_bar"] = rev_ratio_first
    out["rev_ratio_ffill"] = rev_ratio_ffill
    out["ma"] = ma
    out["close"] = close
    return out


def generate_signals(df, atr_n, gap_k, rev_pos, ma_n, hold_max, k_stop):
    ind = indicators(df, atr_n, gap_k, rev_pos, ma_n, hold_max, k_stop)
    close = df["close"]
    low = df["low"]
    high = df["high"]

    first_bar = ind["first_bar"].astype(bool)
    # La barra siguiente a la primera barra de sesion (donde se permite entrar)
    entry_window_bar = first_bar.shift(1).fillna(False)

    g = ind["gap_norm"]
    rev_ratio = ind["rev_ratio_ffill"]
    ma = ind["ma"]
    c_prev = ind["c_prev"]

    gap_condition = g < -gap_k
    reversal_condition = rev_ratio > rev_pos
    regime_condition = close > ma

    raw_signal = entry_window_bar & gap_condition & reversal_condition & regime_condition
    raw_signal = raw_signal.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    entry_c_prev = np.nan
    entry_atr = np.nan

    close_arr = close.to_numpy()
    c_prev_arr = c_prev.to_numpy()
    atr_arr = ind["atr"].to_numpy()
    raw_arr = raw_signal.to_numpy()

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            hit_target = close_arr[i] > entry_c_prev
            hit_stop = close_arr[i] < (entry_price - k_stop * entry_atr) if not np.isnan(entry_atr) else False
            hit_time = bars_held >= hold_max
            if hit_target or hit_stop or hit_time:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
                entry_c_prev = np.nan
                entry_atr = np.nan
            continue

        if raw_arr[i]:
            entries.iloc[i] = True
            in_position = True
            entry_idx = i
            entry_price = close_arr[i]
            entry_c_prev = c_prev_arr[i]
            entry_atr = atr_arr[i]

    return entries, exits