import pandas as pd
import numpy as np

PARAM_SPACE = {
    "factor_exp": (1.0, 3.0, "float"),
    "ventana_atr": (5, 30, "int"),
    "n_prev": (3, 15, "int"),
    "hold_max": (2, 10, "int"),
    "stop_atr": (0.5, 3.0, "float"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    rango1 = df["high"] - df["low"]
    rango2 = (df["high"] - prev_close).abs()
    rango3 = (df["low"] - prev_close).abs()
    tr = pd.concat([rango1, rango2, rango3], axis=1).max(axis=1)
    return tr


def indicators(df, factor_exp, ventana_atr, n_prev, hold_max, stop_atr):
    tr = _true_range(df)
    # ATR calculado solo con barras estrictamente anteriores (sin la barra actual)
    atr_prev = tr.shift(1).rolling(window=ventana_atr, min_periods=ventana_atr).mean()

    min_low_prev = df["low"].shift(1).rolling(window=n_prev, min_periods=n_prev).min()
    max_vol_prev = df["volume"].shift(1).rolling(window=n_prev, min_periods=n_prev).max()

    expansion = tr > (factor_exp * atr_prev)
    caida = (df["close"] < df["open"]) & (df["close"] < min_low_prev)
    agotamiento = df["volume"] < max_vol_prev

    signal = (expansion & caida & agotamiento).astype(bool)

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr_prev"] = atr_prev
    out["min_low_prev"] = min_low_prev
    out["max_vol_prev"] = max_vol_prev
    out["expansion"] = expansion.astype(float)
    out["caida"] = caida.astype(float)
    out["agotamiento"] = agotamiento.astype(float)
    out["signal"] = signal.astype(float)
    return out


def generate_signals(df, factor_exp, ventana_atr, n_prev, hold_max, stop_atr):
    n = len(df)
    ind = indicators(df, factor_exp, ventana_atr, n_prev, hold_max, stop_atr)

    # copias explícitas y escribibles: evita el error de "assignment destination is read-only"
    signal = ind["signal"].to_numpy(copy=True).astype(bool)
    atr_prev = ind["atr_prev"].to_numpy(copy=True)

    open_ = df["open"].to_numpy(copy=True)
    high = df["high"].to_numpy(copy=True)
    low = df["low"].to_numpy(copy=True)
    close = df["close"].to_numpy(copy=True)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    signal_high = np.nan
    signal_low = np.nan
    atr_at_entry = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            stop_level = signal_low - stop_atr * atr_at_entry
            hit_target = close[i] > signal_high
            hit_stop = close[i] < stop_level
            hit_time = bars_held >= hold_max
            if hit_target or hit_stop or hit_time:
                exits[i] = True
                in_position = False
                entry_idx = -1
                signal_high = np.nan
                signal_low = np.nan
                atr_at_entry = np.nan
            continue

        if i >= 1 and signal[i - 1] and not np.isnan(atr_prev[i]):
            signal_bar = i - 1
            no_new_low = low[i] >= low[signal_bar]
            if no_new_low:
                entries[i] = True
                in_position = True
                entry_idx = i
                signal_high = high[signal_bar]
                signal_low = low[signal_bar]
                atr_at_entry = atr_prev[i]

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s