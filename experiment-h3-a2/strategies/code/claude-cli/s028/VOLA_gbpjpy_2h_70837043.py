import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_atr": (5, 30, "int"),
    "k_exp": (1.0, 3.0, "float"),
    "k_con": (0.3, 1.0, "float"),
    "hold_bars": (3, 20, "int"),
    "pct_low": (0.1, 0.5, "float"),
}


def indicators(df, n_atr, k_exp, k_con, hold_bars, pct_low):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    # ATR calculado solo con información hasta la barra anterior (sin la barra actual)
    atr_prior = tr.shift(1).rolling(window=n_atr, min_periods=n_atr).mean()

    rng = high - low
    close_pos = (close - low) / rng.replace(0, np.nan)

    tr3_mean = tr.rolling(window=3, min_periods=3).mean()

    out = pd.DataFrame(
        {
            "true_range": tr,
            "atr_prior": atr_prior,
            "close_pos_in_range": close_pos,
            "tr3_mean": tr3_mean,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_atr, k_exp, k_con, hold_bars, pct_low):
    ind = indicators(df, n_atr, k_exp, k_con, hold_bars, pct_low)

    tr = ind["true_range"]
    atr_prior = ind["atr_prior"]
    close_pos = ind["close_pos_in_range"]
    tr3_mean = ind["tr3_mean"]

    expansion = tr > (k_exp * atr_prior)
    bearish_close = close_pos <= pct_low
    raw_signal = (expansion & bearish_close).fillna(False)

    # La entrada se ejecuta en la apertura de la barra siguiente a la señal
    entry_trigger = raw_signal.shift(1).fillna(False)

    contraction = (tr3_mean < (k_con * atr_prior)).fillna(False)

    n = len(df)
    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    entry_trigger_vals = entry_trigger.to_numpy()
    contraction_vals = contraction.to_numpy()

    in_position = False
    bars_since_entry = 0

    for i in range(n):
        if in_position:
            bars_since_entry += 1
            if contraction_vals[i] or bars_since_entry >= hold_bars:
                exits_arr[i] = True
                in_position = False
                bars_since_entry = 0
        else:
            if entry_trigger_vals[i]:
                entries_arr[i] = True
                in_position = True
                bars_since_entry = 0

    entries = pd.Series(entries_arr, index=df.index, dtype=bool)
    exits = pd.Series(exits_arr, index=df.index, dtype=bool)

    return entries, exits