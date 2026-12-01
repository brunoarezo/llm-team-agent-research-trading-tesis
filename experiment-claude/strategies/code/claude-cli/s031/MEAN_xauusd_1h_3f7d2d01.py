import pandas as pd
import numpy as np

PARAM_SPACE = {
    "q_cierre": (0.05, 0.60, "float"),
    "n_tend": (10, 100, "int"),
    "stop_atr": (0.3, 3.0, "float"),
    "n_atr": (5, 30, "int"),
    "hold_n": (3, 40, "int"),
}


def indicators(df, q_cierre, n_tend, stop_atr, n_atr, hold_n):
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]

    rango = high - low
    rango_prev = rango.shift(1)

    close_prev = close.shift(1)
    open_prev = open_.shift(1)

    # cuerpo de la barra (continuo): negativo = bajista
    body_t = close - open_
    body_prev = body_prev = (close_prev - open_prev)

    # posicion del cierre dentro de su propio rango (0 = en el low, 1 = en el high)
    rango_safe = rango.replace(0.0, np.nan)
    close_pos = (close - low) / rango_safe

    # filtro de regimen: media movil simple causal
    sma_tend = close.rolling(n_tend, min_periods=n_tend).mean()

    # ATR causal (true range con cierre previo)
    tr1 = high - low
    tr2 = (high - close_prev).abs()
    tr3 = (low - close_prev).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(n_atr, min_periods=n_atr).mean()

    out = pd.DataFrame(index=df.index)
    out["rango"] = rango
    out["rango_prev"] = rango_prev
    out["body_t"] = body_t
    out["body_prev"] = body_prev
    out["close_pos"] = close_pos
    out["sma_tend"] = sma_tend
    out["atr"] = atr
    return out


def generate_signals(df, q_cierre, n_tend, stop_atr, n_atr, hold_n):
    ind = indicators(df, q_cierre, n_tend, stop_atr, n_atr, hold_n)

    close = df["close"]
    high = df["high"]
    low = df["low"]

    cond_a = (ind["body_t"] < 0) & (ind["body_prev"] < 0)
    cond_b = ind["rango"] < ind["rango_prev"]
    cond_c = ind["close_pos"] < q_cierre
    cond_d = close > ind["sma_tend"]

    signal = (cond_a & cond_b & cond_c & cond_d).fillna(False).to_numpy()

    n = len(df)
    close_vals = close.to_numpy(dtype=float)
    high_vals = high.to_numpy(dtype=float)
    low_vals = low.to_numpy(dtype=float)
    atr_vals = ind["atr"].to_numpy(dtype=float)

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    pending_entry = False
    in_position = False
    entry_high = np.nan
    stop_level = np.nan
    bars_held = 0

    for i in range(n):
        if pending_entry:
            pending_entry = False
            if not np.isnan(atr_vals[i]) and not np.isnan(high_vals[i]) and not np.isnan(low_vals[i]):
                entries_arr[i] = True
                in_position = True
                entry_high = high_vals[i]
                stop_level = low_vals[i] - stop_atr * atr_vals[i]
                bars_held = 0
            continue

        if in_position:
            bars_held += 1
            c = close_vals[i]
            hit_target = c > entry_high
            hit_stop = c < stop_level
            hit_time = bars_held >= hold_n
            if hit_target or hit_stop or hit_time:
                exits_arr[i] = True
                in_position = False
            continue

        if signal[i]:
            pending_entry = True

    entries = pd.Series(entries_arr, index=df.index, dtype=bool)
    exits = pd.Series(exits_arr, index=df.index, dtype=bool)

    return entries, exits