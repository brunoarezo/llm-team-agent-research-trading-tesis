import pandas as pd
import numpy as np

PARAM_SPACE = {
    "mult_exp": (1.2, 3.0, "float"),
    "n_atr": (5, 30, "int"),
    "n_ma": (5, 50, "int"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, mult_exp, n_atr, n_ma, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]
    prev_close = close.shift(1)

    true_range = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    # Media del rango verdadero de las n_atr barras PREVIAS a la actual
    # (shift(1) antes del rolling evita incluir la barra en curso).
    avg_range = true_range.shift(1).rolling(window=n_atr, min_periods=n_atr).mean()

    range_ratio = true_range / avg_range

    sma_ma = close.rolling(window=n_ma, min_periods=n_ma).mean()

    stabilization = close - open_

    out = pd.DataFrame(
        {
            "true_range": true_range,
            "avg_range": avg_range,
            "range_ratio": range_ratio,
            "sma_ma": sma_ma,
            "stabilization": stabilization,
        },
        index=df.index,
    )
    return out


def generate_signals(df, mult_exp, n_atr, n_ma, hold_max):
    ind = indicators(df, mult_exp, n_atr, n_ma, hold_max)

    close = df["close"]
    open_ = df["open"]
    prev_close = close.shift(1)

    # Barra k: expansión de rango con cierre a la baja respecto a k-1.
    trigger = (ind["true_range"] > mult_exp * ind["avg_range"]) & (close < prev_close)

    # La confirmación se evalúa en la barra k+1 (la siguiente a la barra
    # que disparó), usando solo datos de esa misma barra cerrada.
    trigger_prev = trigger.shift(1).fillna(False).astype(bool)
    stabilized = close >= open_
    entries_raw = (trigger_prev & stabilized).fillna(False).astype(bool)

    n = len(df)
    close_vals = close.values
    sma_vals = ind["sma_ma"].values
    entries_raw_vals = entries_raw.values

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_since_entry = 0

    for i in range(n):
        if in_position:
            bars_since_entry += 1
            exit_cond = False
            sma_i = sma_vals[i]
            if not np.isnan(sma_i) and close_vals[i] > sma_i:
                exit_cond = True
            if bars_since_entry >= hold_max:
                exit_cond = True
            if exit_cond:
                exits_arr[i] = True
                in_position = False
                bars_since_entry = 0
        else:
            if entries_raw_vals[i]:
                entries_arr[i] = True
                in_position = True
                bars_since_entry = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits