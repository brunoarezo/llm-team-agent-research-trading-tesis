import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "b": (0.1, 0.5, "float"),
    "d": (0.02, 0.25, "float"),
}

W = 15
M_REQ = 2
H = 5
MIN_SEP = 2
ATR_LEN = 50
TARGET_EXIT_ATR = 0.6


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, b, d):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    tr = _true_range(df)
    atr = tr.rolling(ATR_LEN, min_periods=ATR_LEN).mean()

    # S: minimo de low en las W barras anteriores a t (sin incluir t)
    S = low.shift(1).rolling(W, min_periods=W).min()

    # Rango alto/bajo de las W barras anteriores a t, para el objetivo de salida
    window_high = high.shift(1).rolling(W, min_periods=W).max()
    window_low = low.shift(1).rolling(W, min_periods=W).min()
    window_mid = window_low + 0.5 * (window_high - window_low)

    n = len(df)
    band_upper = np.full(n, np.nan)
    m_obs = np.full(n, np.nan)

    low_arr = low.to_numpy()
    S_arr = S.to_numpy()
    atr_arr = atr.to_numpy()

    for i in range(n):
        if i < W:
            continue
        s_val = S_arr[i]
        atr_val = atr_arr[i]
        if np.isnan(s_val) or np.isnan(atr_val):
            continue
        upper = s_val + b * atr_val
        band_upper[i] = upper
        count = 0
        last_touch_idx = -10
        for j in range(i - W, i):
            if j < 0:
                continue
            lo = low_arr[j]
            if np.isnan(lo):
                continue
            if s_val <= lo <= upper:
                if j - last_touch_idx >= MIN_SEP:
                    count += 1
                    last_touch_idx = j
        m_obs[i] = count

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["S"] = S
    out["band_upper"] = band_upper
    out["m_obs"] = m_obs
    out["window_mid"] = window_mid
    out["perforation_level"] = S - d * atr
    out["target_exit_level"] = window_mid
    out["stop_exit_level"] = S - TARGET_EXIT_ATR * atr
    out["bar_position"] = (close - low) / (high - low).replace(0, np.nan)
    return out


def generate_signals(df, b, d):
    ind = indicators(df, b, d)

    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]
    idx = df.index

    not_midnight = pd.Series(idx.hour != 0, index=idx) if hasattr(idx, "hour") else pd.Series(True, index=idx)

    S = ind["S"]
    atr = ind["atr"]
    m_obs = ind["m_obs"]
    window_mid = ind["window_mid"]

    cond_touches = m_obs >= M_REQ
    cond_perforation = low < (S - d * atr)
    cond_fail = close > S
    bar_range = (high - low)
    cond_upper_half = close >= (low + 0.5 * bar_range)

    valid = S.notna() & atr.notna() & m_obs.notna()

    entries = (
        not_midnight
        & valid
        & cond_touches
        & cond_perforation
        & cond_fail
        & cond_upper_half
    ).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=idx)

    entry_positions = np.flatnonzero(entries.to_numpy())
    close_arr = close.to_numpy()
    low_arr = low.to_numpy()
    S_arr = S.to_numpy()
    atr_arr = atr.to_numpy()
    wmid_arr = window_mid.to_numpy()
    hour_arr = idx.hour if hasattr(idx, "hour") else np.zeros(n)

    for e in entry_positions:
        s_val = S_arr[e]
        atr_val = atr_arr[e]
        target = wmid_arr[e]
        stop_level = s_val - TARGET_EXIT_ATR * atr_val
        fixed_exit = min(e + H, n - 1)

        exit_idx = None
        for j in range(e + 1, min(e + H, n - 1) + 1):
            c = close_arr[j]
            if not np.isnan(target) and c > target:
                exit_idx = j
                break
            if not np.isnan(stop_level) and c < stop_level:
                exit_idx = j
                break
        if exit_idx is None:
            exit_idx = fixed_exit

        # Si la barra de liquidacion es medianoche, liquidar en la siguiente
        if exit_idx < n:
            try:
                if hour_arr[exit_idx] == 0 and exit_idx + 1 < n:
                    exit_idx = exit_idx + 1
            except Exception:
                pass

        if exit_idx < n:
            exits.iloc[exit_idx] = True

    return entries, exits