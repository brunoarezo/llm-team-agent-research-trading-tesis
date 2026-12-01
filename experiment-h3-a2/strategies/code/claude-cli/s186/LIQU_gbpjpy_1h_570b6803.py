import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n": (5, 30, "int"),
    "atr_n": (7, 30, "int"),
    "r": (1.0, 3.0, "float"),
    "sma_n": (100, 300, "int"),
    "hold_max": (5, 30, "int"),
}


def indicators(df, n, atr_n, r, sma_n, hold_max):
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
    atr = tr.rolling(atr_n).mean()

    # L = mínimo de las n barras ANTERIORES a la actual (excluye la actual)
    L = low.shift(1).rolling(n).min()

    # Máximo de las n barras previas a la entrada (usado también como objetivo de salida)
    H = high.shift(1).rolling(n).max()

    bar_range = high - low
    sma = close.rolling(sma_n).mean()

    sweep = (low < L).astype(float)
    reclaim = (close > L).astype(float)
    forced_range = (bar_range > r * atr).astype(float)
    uptrend = (close > sma).astype(float)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["L_prev_min"] = L
    out["H_prev_max"] = H
    out["bar_range"] = bar_range
    out["sma"] = sma
    out["sweep"] = sweep
    out["reclaim"] = reclaim
    out["forced_range"] = forced_range
    out["uptrend"] = uptrend

    return out


def generate_signals(df, n, atr_n, r, sma_n, hold_max):
    ind = indicators(df, n, atr_n, r, sma_n, hold_max)

    high = df["high"]
    low = df["low"]
    close = df["close"]

    L = ind["L_prev_min"]
    H = ind["H_prev_max"]
    atr = ind["atr"]

    setup = (
        (low < L)
        & (close > L)
        & ((high - low) > r * atr)
        & (close > ind["sma"])
        & L.notna()
        & H.notna()
        & atr.notna()
        & ind["sma"].notna()
    )

    # La entrada se ejecuta en la apertura de la barra SIGUIENTE a la señal.
    entries = setup.shift(1).fillna(False).astype(bool)

    n_bars = len(df)
    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    high_arr = high.to_numpy()
    low_arr = low.to_numpy()
    H_arr = H.to_numpy()
    atr_arr = atr.to_numpy()

    exits_arr = np.zeros(n_bars, dtype=bool)

    in_position = False
    entry_idx = -1
    entry_low = np.nan
    target = np.nan
    stop_level = np.nan
    bars_held = 0
    stop_atr = 1.0  # componente fija de la tesis (no es un parámetro libre)

    for i in range(n_bars):
        if in_position:
            bars_held += 1
            hit_target = (not np.isnan(target)) and (high_arr[i] > target)
            hit_stop = (not np.isnan(stop_level)) and (close_arr[i] < stop_level)
            timed_out = bars_held >= hold_max

            if hit_target or hit_stop or timed_out:
                exits_arr[i] = True
                in_position = False
                entry_idx = -1
                bars_held = 0
                target = np.nan
                stop_level = np.nan

        if (not in_position) and entries_arr[i]:
            in_position = True
            entry_idx = i
            bars_held = 0
            entry_low = low_arr[i]
            # H_arr[i] corresponde al máximo de las n barras previas a la
            # barra de la señal, que es la barra anterior a esta entrada.
            target = H_arr[i - 1] if i - 1 >= 0 else np.nan
            a = atr_arr[i]
            stop_level = entry_low - stop_atr * a if not np.isnan(a) else np.nan

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits