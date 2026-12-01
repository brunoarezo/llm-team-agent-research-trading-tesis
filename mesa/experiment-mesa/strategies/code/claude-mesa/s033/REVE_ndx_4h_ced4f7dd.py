import pandas as pd
import numpy as np

PARAM_SPACE = {
    "drop_min": (0.3, 2.0, "float"),
    "rng_max": (0.5, 2.0, "float"),
    "hold": (2, 9, "int"),
    "stop_atr": (0.5, 3.0, "float"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def indicators(df, drop_min, rng_max, hold, stop_atr):
    w = 4

    tr = _true_range(df)

    # ATR(20) calculado sobre las 20 barras que terminan en t-w,
    # estrictamente anterior a la ventana [t-w+1 .. t].
    atr_pre_base = tr.rolling(window=20, min_periods=20).mean()
    atr_pre = atr_pre_base.shift(w)

    # Profundidad de la caída en la ventana w: close[t-w] - close[t]
    drop = df["close"].shift(w) - df["close"]

    # Eje discriminante: rango máximo de las barras t-3..t (true range)
    rng_max_window = tr.rolling(window=w, min_periods=w).max()

    drop_norm = drop / atr_pre
    rng_norm = rng_max_window / atr_pre

    out = pd.DataFrame(index=df.index)
    out["atr_pre"] = atr_pre
    out["drop"] = drop
    out["drop_norm"] = drop_norm
    out["rng_max_window"] = rng_max_window
    out["rng_norm"] = rng_norm
    return out


def generate_signals(df, drop_min, rng_max, hold, stop_atr):
    hold = int(min(hold, 9))

    ind = indicators(df, drop_min, rng_max, hold, stop_atr)
    atr_pre = ind["atr_pre"]
    drop_norm = ind["drop_norm"]
    rng_norm = ind["rng_norm"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    valid = atr_pre.notna() & drop_norm.notna() & rng_norm.notna()
    cond_drop = drop_norm >= drop_min
    cond_rng = rng_norm <= rng_max
    signal_t = valid & cond_drop & cond_rng  # señal evaluada al cierre de la barra t

    close = df["close"].values
    sig = signal_t.values
    atr_arr = atr_pre.values

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    entry_atr = np.nan

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    i = 0
    while i < n:
        if not in_position:
            # señal detectada al cierre de la barra i-1 (t), se entra en la
            # apertura de la barra siguiente, que es la posición i.
            if i >= 1 and sig[i - 1]:
                entries_arr[i] = True
                in_position = True
                entry_idx = i
                entry_price = close[i]
                entry_atr = atr_arr[i - 1]
                i += 1
                continue
        else:
            bars_held = i - entry_idx
            # Stop: evaluado a cierre de la barra anterior, ejecutado en la
            # apertura de esta barra.
            stop_hit_prev_close = (
                not np.isnan(entry_atr)
                and close[i - 1] < entry_price - stop_atr * entry_atr
            )
            hold_hit = bars_held >= hold

            if stop_hit_prev_close or hold_hit:
                exits_arr[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
                entry_atr = np.nan
        i += 1

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits