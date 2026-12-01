import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "frac_cierre": (0.55, 0.9, "float"),
    "k_cola": (0.5, 3.0, "float"),
    "n_ma": (10, 60, "int"),
    "hold_bars": (2, 20, "int"),
}


def indicators(df, frac_cierre, k_cola, n_ma, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    rango = (high - low).replace(0, np.nan)
    pct_cierre = (close - low) / rango

    cola_inferior = np.minimum(open_, close) - low

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=14, min_periods=14).mean()

    ma = close.rolling(window=n_ma, min_periods=n_ma).mean()

    cola_ratio = cola_inferior / atr.replace(0, np.nan)

    out = pd.DataFrame(
        {
            "pct_cierre": pct_cierre,
            "cola_inferior": cola_inferior,
            "atr": atr,
            "cola_ratio": cola_ratio,
            "ma": ma,
        },
        index=df.index,
    )
    return out


def generate_signals(df, frac_cierre, k_cola, n_ma, hold_bars):
    ind = indicators(df, frac_cierre, k_cola, n_ma, hold_bars)

    cond_cierre = ind["pct_cierre"] > frac_cierre
    cond_cola = ind["cola_ratio"] > k_cola
    cond_debilidad = df["close"] < ind["ma"]

    signal = (cond_cierre & cond_cola & cond_debilidad).fillna(False)

    n = len(df)
    high = df["high"].to_numpy()
    low = df["low"].to_numpy()
    close = df["close"].to_numpy()
    signal_arr = signal.to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    sig_high = np.nan
    sig_low = np.nan
    bars_held = 0

    for i in range(n):
        if not in_position:
            if i >= 1 and signal_arr[i - 1]:
                entries_arr[i] = True
                in_position = True
                sig_high = high[i - 1]
                sig_low = low[i - 1]
                bars_held = 0
        else:
            bars_held += 1
            exit_now = False
            if close[i] > sig_high:
                exit_now = True
            elif close[i] < sig_low:
                exit_now = True
            elif bars_held >= hold_bars:
                exit_now = True

            if exit_now:
                exits_arr[i] = True
                in_position = False

    entries = pd.Series(entries_arr, index=df.index, dtype=bool)
    exits = pd.Series(exits_arr, index=df.index, dtype=bool)

    return entries, exits