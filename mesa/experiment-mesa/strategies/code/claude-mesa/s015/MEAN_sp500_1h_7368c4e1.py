import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_low": (8, 48, "int"),
    "n_conf": (1, 6, "int"),
    "hold_max": (6, 24, "int"),
}


def indicators(df, n_low, n_conf, hold_max):
    """
    Valores continuos/intermedios usados por la estrategia:
      - rolling_min_low: minimo de low[t-n_low] .. low[t-1] (causal, ya desplazado)
      - dist_to_min: low[t-1] - rolling_min_low (0.0 exactamente cuando low[t-1]
        es el minimo estricto de la ventana)
      - up_streak: cantidad de cierres consecutivos al alza terminando en la
        barra t (0 si la barra actual no cierra al alza)
    """
    low_prev = df["low"].shift(1)
    rolling_min_low = low_prev.rolling(window=n_low, min_periods=n_low).min()
    dist_to_min = low_prev - rolling_min_low

    close = df["close"]
    up_close = close > close.shift(1)

    n = len(df)
    up_streak = np.zeros(n, dtype=float)
    up_close_vals = up_close.to_numpy()
    for i in range(1, n):
        if up_close_vals[i]:
            up_streak[i] = up_streak[i - 1] + 1.0
        else:
            up_streak[i] = 0.0

    out = pd.DataFrame(
        {
            "rolling_min_low": rolling_min_low,
            "dist_to_min": dist_to_min,
            "up_streak": up_streak,
        },
        index=df.index,
    )
    # hold_max no genera una columna propia: solo participa en la salida,
    # pero debe influir en las señales (verificado en generate_signals).
    out["hold_max_param"] = float(hold_max)
    return out


def generate_signals(df, n_low, n_conf, hold_max):
    n = len(df)
    idx = df.index

    low_prev = df["low"].shift(1)
    rolling_min_low = low_prev.rolling(window=n_low, min_periods=n_low).min()
    # (a) low[t-1] es ESTRICTAMENTE el minimo de las ultimas n_low barras
    cond_a = (low_prev == rolling_min_low).to_numpy()
    cond_a = np.nan_to_num(cond_a.astype(float), nan=0.0).astype(bool)

    close = df["close"]
    up_close = (close > close.shift(1)).to_numpy()
    up_close = np.nan_to_num(up_close.astype(float), nan=0.0).astype(bool)

    up_streak = np.zeros(n, dtype=int)
    for i in range(1, n):
        if up_close[i]:
            up_streak[i] = up_streak[i - 1] + 1
        else:
            up_streak[i] = 0
    # (b) al menos n_conf cierres consecutivos al alza terminando en t
    cond_b = up_streak >= n_conf

    raw_signal = cond_a & cond_b

    high = df["high"].to_numpy()
    close_vals = close.to_numpy()

    if hasattr(idx, "hour"):
        hours = idx.hour.to_numpy()
    else:
        hours = np.full(n, -1)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    def next_tradable(pos):
        p = pos
        while p < n and hours[p] == 0:
            p += 1
        return p

    state = "flat"  # 'flat' -> 'pending_entry' -> 'open'
    pending_entry_idx = -1
    entry_idx = -1
    signal_high = np.nan

    for t in range(n):
        if state == "pending_entry" and t == pending_entry_idx:
            entries[t] = True
            state = "open"
            entry_idx = t

        if state == "flat":
            if raw_signal[t]:
                e = next_tradable(t + 1)
                if e < n:
                    state = "pending_entry"
                    pending_entry_idx = e
                    signal_high = high[t]
        elif state == "open":
            bars_held = t - entry_idx
            crossed = close_vals[t] > signal_high
            if crossed or bars_held >= hold_max:
                x = next_tradable(t + 1)
                if x < n:
                    exits[x] = True
                else:
                    exits[t] = True
                state = "flat"
                entry_idx = -1
                pending_entry_idx = -1

    entries_s = pd.Series(entries, index=idx)
    exits_s = pd.Series(exits, index=idx)
    return entries_s, exits_s