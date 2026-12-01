import numpy as np
import pandas as pd

PARAM_SPACE = {
    "w": (2, 8, "int"),
    "n_look": (12, 90, "int"),
    "inval": (0.5, 2.5, "float"),
    "rr": (1.6, 4.0, "float"),
}


def _atr(df, n):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(n, min_periods=n).mean()


def _fractal_pivot_high(df, w):
    high = df["high"].to_numpy()
    n = len(high)
    is_pivot = np.zeros(n, dtype=bool)
    for s in range(w, n - w):
        window = high[s - w : s + w + 1]
        center = high[s]
        if center == window.max() and np.sum(window == center) == 1:
            is_pivot[s] = True
    return pd.Series(is_pivot, index=df.index)


def _nearest_pivot_level(df, w, n_look):
    high = df["high"].to_numpy()
    close = df["close"].to_numpy()
    n = len(df)
    is_pivot = _fractal_pivot_high(df, w).to_numpy()

    level = np.full(n, np.nan)

    for t in range(n):
        lo = t - n_look
        hi = t - w
        if lo < 0:
            lo = 0
        candidates = []
        if hi >= lo:
            for s in range(lo, hi + 1):
                if s < 0 or s >= n:
                    continue
                if is_pivot[s] and t - 1 >= 0 and high[s] > close[t - 1]:
                    candidates.append(high[s])
        if candidates:
            level[t] = min(candidates)
        else:
            win_lo = t - n_look
            win_hi = t - 1
            if win_lo < 0:
                win_lo = 0
            if win_hi >= win_lo:
                level[t] = np.nanmax(high[win_lo : win_hi + 1])
            else:
                level[t] = np.nan

    return pd.Series(level, index=df.index)


def indicators(df, w, n_look, inval, rr):
    w = int(w)
    n_look = int(n_look)

    atr20 = _atr(df, 20)
    level = _nearest_pivot_level(df, w, n_look)

    out = pd.DataFrame(index=df.index)
    out["level"] = level
    out["atr20"] = atr20
    out["close"] = df["close"]
    out["dist_to_level"] = df["close"] - level
    return out


def _is_midnight(idx):
    try:
        return idx.hour == 0
    except AttributeError:
        return False


def generate_signals(df, w, n_look, inval, rr):
    w = int(w)
    n_look = int(n_look)

    n = len(df)
    close = df["close"].to_numpy()
    high = df["high"].to_numpy()
    low = df["low"].to_numpy()
    idx = df.index

    level_series = _nearest_pivot_level(df, w, n_look)
    atr_series = _atr(df, 20)
    level = level_series.to_numpy()
    atr20 = atr_series.to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    is_midnight = np.zeros(n, dtype=bool)
    for i in range(n):
        is_midnight[i] = _is_midnight(idx[i])

    in_position = False
    entry_bar = -1
    E = np.nan
    A = np.nan
    hold_bars = 0

    MAX_HOLD = 18

    t = 0
    while t < n:
        if in_position:
            hold_bars = t - entry_bar
            c = close[t]
            invalidated = c <= E - inval * A
            hit_target = c >= E + rr * A
            timed_out = hold_bars >= MAX_HOLD

            exit_bar = None
            if invalidated or hit_target or timed_out:
                exit_bar = t
                if is_midnight[t] and t + 1 < n:
                    exit_bar = t + 1

            if exit_bar is not None:
                if exit_bar < n:
                    exits[exit_bar] = True
                in_position = False
                E = np.nan
                A = np.nan
                entry_bar = -1
                if exit_bar is not None and exit_bar > t:
                    t = exit_bar
                    continue
            t += 1
            continue

        if t < 1:
            t += 1
            continue

        L_t = level[t]
        L_prev = level[t - 1] if t - 1 >= 0 else np.nan

        if np.isnan(L_t):
            t += 1
            continue

        cond_now = close[t] > L_t
        cond_prev = close[t - 1] <= L_t

        if cond_now and cond_prev:
            L_signal = L_t
            A_candidate = atr20[t]
            E_candidate = close[t]

            if np.isnan(A_candidate):
                t += 1
                continue

            if is_midnight[t] and t + 1 < n:
                exec_bar = t + 1
                target_level = E_candidate + rr * A_candidate
                inval_level = E_candidate - inval * A_candidate
                exec_close = close[exec_bar]
                if exec_close >= target_level or exec_close <= inval_level:
                    t += 1
                    continue
                entries[exec_bar] = True
                in_position = True
                entry_bar = exec_bar
                E = E_candidate
                A = A_candidate
                t = exec_bar + 1
                continue
            else:
                entries[t] = True
                in_position = True
                entry_bar = t
                E = E_candidate
                A = A_candidate
                t += 1
                continue

        t += 1

    entries_s = pd.Series(entries, index=idx)
    exits_s = pd.Series(exits, index=idx)
    return entries_s, exits_s