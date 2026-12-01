import pandas as pd
import numpy as np

PARAM_SPACE = {
    "act_win": (10, 60, "int"),
    "act_hi_pct": (65.0, 92.0, "float"),
    "ma_n": (10, 60, "int"),
    "band_k": (0.2, 2.5, "float"),
    "hold_bars": (3, 24, "int"),
}


def _activity(df, act_win):
    vol_mean = df["volume"].rolling(act_win, min_periods=act_win).mean()
    act = df["volume"] / vol_mean
    return act


def _atr(df, n):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(n, min_periods=n).mean()


def indicators(df, act_win, act_hi_pct, ma_n, band_k, hold_bars):
    act = _activity(df, act_win)

    # Umbral de actividad "alta" (percentil act_hi_pct), calculado de forma
    # expansiva usando solo información pasada (sin usar el futuro).
    act_hi = act.expanding(min_periods=act_win).quantile(act_hi_pct / 100.0)

    ma = df["close"].rolling(ma_n, min_periods=ma_n).mean()
    sd = df["close"].rolling(ma_n, min_periods=ma_n).std()
    lower_band = ma - band_k * sd

    atr_n = max(int(ma_n // 2), 5)
    atr = _atr(df, atr_n)

    peak = (act >= act_hi).astype(float)
    displaced_down = (df["close"] < lower_band).astype(float)

    out = pd.DataFrame(index=df.index)
    out["activity"] = act
    out["act_hi_threshold"] = act_hi
    out["peak"] = peak
    out["ma"] = ma
    out["lower_band"] = lower_band
    out["displaced_down"] = displaced_down
    out["atr"] = atr
    return out


def generate_signals(df, act_win, act_hi_pct, ma_n, band_k, hold_bars):
    ind = indicators(df, act_win, act_hi_pct, ma_n, band_k, hold_bars)

    act = ind["activity"]
    peak = ind["peak"] == 1.0
    ma = ind["ma"]
    displaced_down = ind["displaced_down"] == 1.0
    atr = ind["atr"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    low = df["low"].values
    close = df["close"].values
    act_vals = act.values
    peak_vals = peak.values
    disp_vals = displaced_down.values
    ma_vals = ma.values
    atr_vals = atr.values

    valid_from = max(act_win, ma_n) + 1

    entry_idx = []  # (entry position, ref_low = low[t], stop level)
    stop_atr = 1.5  # nivel fijo de invalidación de estructura; no es parámetro libre

    for t in range(max(valid_from - 1, 0), n - 1):
        if not peak_vals[t]:
            continue
        if np.isnan(act_vals[t]) or np.isnan(act_vals[t + 1]):
            continue
        if np.isnan(ma_vals[t]) or np.isnan(atr_vals[t]):
            continue

        cond_contraction = act_vals[t + 1] < act_vals[t]
        cond_no_new_low = low[t + 1] >= low[t]
        cond_displaced = disp_vals[t]

        if cond_contraction and cond_no_new_low and cond_displaced:
            entry_pos = t + 1
            ref_low = low[t]
            stop_level = ref_low - stop_atr * atr_vals[t]
            entries.iloc[entry_pos] = True
            entry_idx.append((entry_pos, stop_level))

    # Gestión de salidas: por tiempo (hold_bars), por reversión (close cruza
    # la media móvil) o por invalidación de estructura (stop bajo low[t]).
    for entry_pos, stop_level in entry_idx:
        exit_pos = None
        limit = min(entry_pos + hold_bars, n - 1)
        for j in range(entry_pos, limit + 1):
            if j == entry_pos:
                continue
            if np.isnan(ma_vals[j]):
                continue
            if close[j] >= ma_vals[j]:
                exit_pos = j
                break
            if close[j] < stop_level:
                exit_pos = j
                break
        if exit_pos is None:
            exit_pos = limit
        exits.iloc[exit_pos] = True

    return entries, exits