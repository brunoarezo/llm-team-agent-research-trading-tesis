import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_break": (6, 30, "int"),
    "stop_atr": (0.5, 3.0, "float"),
    "tp_r": (1.0, 4.0, "float"),
}

_HOLD_BARS = 12  # tope de tenencia, constante, no es clave de grilla
_ATR_WINDOW = 12  # ventana de ATR, constante, no es clave de grilla


def indicators(df, n_break, stop_atr, tp_r):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]
    n = len(df)

    close_vals = close.values
    volume_vals = volume.values

    vmed = np.full(n, np.nan)
    Hh = np.full(n, np.nan)
    Hl = np.full(n, np.nan)

    for t in range(n):
        start = t - n_break
        if start < 0:
            continue
        win_vol = volume_vals[start:t]
        win_close = close_vals[start:t]
        if win_vol.size == 0:
            continue
        med = np.median(win_vol)
        vmed[t] = med
        mask_h = win_vol > med
        mask_l = ~mask_h
        if mask_h.any():
            Hh[t] = win_close[mask_h].max()
        if mask_l.any():
            Hl[t] = win_close[mask_l].max()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=_ATR_WINDOW, min_periods=_ATR_WINDOW).mean()

    out = pd.DataFrame(index=df.index)
    out["vmed"] = vmed
    out["Hh"] = Hh
    out["Hl"] = Hl
    out["atr"] = atr.values
    return out


def generate_signals(df, n_break, stop_atr, tp_r):
    ind = indicators(df, n_break, stop_atr, tp_r)

    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]

    hour_vals = df.index.hour
    hour_series = pd.Series(hour_vals, index=df.index)

    breakout_cond = (close > ind["Hh"]) & (ind["Hh"] > ind["Hl"])
    valid_breakout_hour = hour_series.isin([8, 12, 16])
    signal = (breakout_cond & valid_breakout_hour).fillna(False).to_numpy()

    open_vals = open_.to_numpy()
    high_vals = high.to_numpy()
    low_vals = low.to_numpy()
    atr_vals = ind["atr"].to_numpy()
    hour_arr = np.asarray(hour_vals)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    i = 1
    while i < n:
        if signal[i - 1]:
            atr_t = atr_vals[i - 1]
            if not np.isnan(atr_t) and atr_t > 0:
                entry_price = open_vals[i]
                risk = stop_atr * atr_t
                stop_price = entry_price - risk
                target_price = entry_price + tp_r * risk

                entries[i] = True

                exit_bar = None
                reason_tenure = False
                found = False
                for k in range(_HOLD_BARS):
                    j = i + k
                    if j >= n:
                        exit_bar = n - 1
                        reason_tenure = True
                        found = True
                        break
                    if low_vals[j] <= stop_price or high_vals[j] >= target_price:
                        exit_bar = j
                        reason_tenure = False
                        found = True
                        break
                if not found:
                    exit_bar = min(i + _HOLD_BARS - 1, n - 1)
                    reason_tenure = True

                if reason_tenure:
                    if hour_arr[exit_bar] == 20:
                        exit_bar = min(exit_bar + 2, n - 1)
                    elif hour_arr[exit_bar] == 0:
                        exit_bar = min(exit_bar + 1, n - 1)
                else:
                    if hour_arr[exit_bar] == 0:
                        exit_bar = min(exit_bar + 1, n - 1)

                exits[exit_bar] = True
                i = exit_bar + 1
                continue
        i += 1

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits