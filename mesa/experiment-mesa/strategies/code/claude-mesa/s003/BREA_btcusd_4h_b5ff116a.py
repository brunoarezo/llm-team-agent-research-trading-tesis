import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_range": (8, 70, "int"),
    "n_swing": (5, 25, "int"),
    "rr": (1.2, 5.5, "float"),
    "hold_bars": (5, 80, "int"),
}


def indicators(df, n_range, n_swing, rr, hold_bars):
    close = df["close"]
    low = df["low"]
    high = df["high"]

    prev_close = close.shift(1)

    # L = max(close[t-n_range .. t-1])  -> rolling max of prev_close over n_range bars
    L = prev_close.rolling(window=n_range, min_periods=n_range).max()

    # S = min(low[t-n_swing .. t]) -- swing low including current bar t
    S = low.rolling(window=n_swing + 1, min_periods=n_swing + 1).min()

    # ATR(14) using Wilder-style true range
    prev_close_tr = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close_tr).abs()
    tr3 = (low - prev_close_tr).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr14 = tr.rolling(window=14, min_periods=14).mean()

    D = close - S

    out = pd.DataFrame(index=df.index)
    out["L"] = L
    out["S"] = S
    out["D"] = D
    out["atr14"] = atr14
    out["close_above_L"] = close > L
    return out


def generate_signals(df, n_range, n_swing, rr, hold_bars):
    close = df["close"]
    low = df["low"]
    high = df["high"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    prev_close = close.shift(1)
    L = prev_close.rolling(window=n_range, min_periods=n_range).max()
    L_prev = L.shift(1)
    close_prev = close.shift(1)

    S_series = low.rolling(window=n_swing + 1, min_periods=n_swing + 1).min()

    tr1 = high - low
    tr2 = (high - close.shift(1)).abs()
    tr3 = (low - close.shift(1)).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr14 = tr.rolling(window=14, min_periods=14).mean()

    # hour of bar, to detect the broker's 00:00 bar
    hours = df.index.hour

    close_vals = close.to_numpy()
    L_vals = L.to_numpy()
    L_prev_vals = L_prev.to_numpy()
    close_prev_vals = close_prev.to_numpy()
    S_vals = S_series.to_numpy()
    atr_vals = atr14.to_numpy()
    hours_vals = np.asarray(hours)

    in_position = False
    entry_idx = -1
    E = np.nan
    S_frozen = np.nan
    D_frozen = np.nan

    i = 0
    while i < n:
        if not in_position:
            if i >= 1:
                cur_above = (not np.isnan(L_vals[i])) and (close_vals[i] > L_vals[i])
                prev_above = (not np.isnan(L_prev_vals[i])) and (close_prev_vals[i] > L_prev_vals[i])
                first_cross = cur_above and (not prev_above)

                if first_cross:
                    candidate_i = i
                    # if candidate bar is the 00:00 bar, shift to the 04:00 bar close
                    if hours_vals[candidate_i] == 0 and candidate_i + 1 < n:
                        candidate_i = candidate_i + 1
                        # must still close above the ORIGINAL L (L computed for bar i,
                        # using same lookback window ending at i-1, carried forward)
                        still_above = (not np.isnan(L_vals[i])) and (close_vals[candidate_i] > L_vals[i])
                        if still_above and hours_vals[candidate_i] != 0:
                            E_cand = close_vals[candidate_i]
                            S_cand = S_vals[candidate_i]
                            D_cand = E_cand - S_cand
                            atr_cand = atr_vals[candidate_i]
                            if (not np.isnan(S_cand)) and (not np.isnan(atr_cand)) and D_cand > 0 and D_cand >= 0.5 * atr_cand:
                                entries.iloc[candidate_i] = True
                                in_position = True
                                entry_idx = candidate_i
                                E = E_cand
                                S_frozen = S_cand
                                D_frozen = D_cand
                                i = candidate_i
                    elif hours_vals[candidate_i] != 0:
                        E_cand = close_vals[candidate_i]
                        S_cand = S_vals[candidate_i]
                        D_cand = E_cand - S_cand
                        atr_cand = atr_vals[candidate_i]
                        if (not np.isnan(S_cand)) and (not np.isnan(atr_cand)) and D_cand > 0 and D_cand >= 0.5 * atr_cand:
                            entries.iloc[candidate_i] = True
                            in_position = True
                            entry_idx = candidate_i
                            E = E_cand
                            S_frozen = S_cand
                            D_frozen = D_cand
        else:
            bars_held = i - entry_idx
            invalidation = close_vals[i] <= S_frozen
            target = close_vals[i] >= E + rr * D_frozen
            timeout = bars_held >= hold_bars

            if invalidation or target or timeout:
                exit_i = i
                if hours_vals[exit_i] == 0 and exit_i + 1 < n:
                    exit_i = exit_i + 1
                exits.iloc[exit_i] = True
                in_position = False
                entry_idx = -1
                E = np.nan
                S_frozen = np.nan
                D_frozen = np.nan
                i = exit_i
        i += 1

    return entries, exits