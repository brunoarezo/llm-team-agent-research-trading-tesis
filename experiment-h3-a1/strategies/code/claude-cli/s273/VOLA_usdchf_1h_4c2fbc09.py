import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_atr": (5, 30, "int"),
    "n_lookback": (50, 300, "int"),
    "p_comp": (0.10, 0.35, "float"),
    "n_sesgo": (10, 100, "int"),
    "n_hold": (5, 60, "int"),
}


def _atr(df, n_atr):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(n_atr, min_periods=n_atr).mean()
    return atr


def indicators(df, n_atr, n_lookback, p_comp, n_sesgo, n_hold):
    atr = _atr(df, n_atr)

    atr_pct = atr.rolling(n_lookback, min_periods=n_lookback).quantile(p_comp)
    atr_median = atr.rolling(n_lookback, min_periods=n_lookback).median()

    sma_sesgo = df["close"].rolling(n_sesgo, min_periods=n_sesgo).mean()

    prev_high = df["high"].shift(1)
    prev_low = df["low"].shift(1)
    prev2_high = df["high"].shift(2)
    prev2_low = df["low"].shift(2)
    inside_bar = (prev_high <= prev2_high) & (prev_low >= prev2_low)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_pct_umbral"] = atr_pct
    out["atr_median"] = atr_median
    out["sma_sesgo"] = sma_sesgo
    out["compresion_extrema"] = (atr <= atr_pct).astype(float)
    out["sesgo_alcista"] = (df["close"] > sma_sesgo).astype(float)
    out["inside_bar"] = inside_bar.astype(float)
    return out


def generate_signals(df, n_atr, n_lookback, p_comp, n_sesgo, n_hold):
    ind = indicators(df, n_atr, n_lookback, p_comp, n_sesgo, n_hold)

    compresion = ind["atr"] <= ind["atr_pct_umbral"]
    sesgo_alcista = df["close"] > ind["sma_sesgo"]

    prev_high = df["high"].shift(1)
    prev_low = df["low"].shift(1)
    prev2_high = df["high"].shift(2)
    prev2_low = df["low"].shift(2)
    inside_bar = (prev_high <= prev2_high) & (prev_low >= prev2_low)

    setup = compresion & sesgo_alcista & inside_bar
    # La señal se genera en la barra del setup; la ejecución (apertura de la
    # siguiente barra) la resuelve el motor de backtest al desplazar la
    # entrada un paso hacia adelante respecto a la señal.
    entries = setup.fillna(False)

    entries = entries & entries.notna()

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_vals = df["close"].to_numpy()
    low_vals = df["low"].to_numpy()
    atr_vals = ind["atr"].to_numpy()
    atr_median_vals = ind["atr_median"].to_numpy()

    for i in entry_idx:
        entry_exec_idx = i + 1
        if entry_exec_idx >= n:
            continue
        entry_low = low_vals[entry_exec_idx]
        exit_pos = None
        limit = min(n - 1, entry_exec_idx + n_hold)
        for j in range(entry_exec_idx + 1, limit + 1):
            expansion = (not np.isnan(atr_vals[j])) and (not np.isnan(atr_median_vals[j])) and (atr_vals[j] > atr_median_vals[j])
            invalidada = close_vals[j] < entry_low
            if expansion or invalidada:
                exit_pos = j
                break
        if exit_pos is None:
            exit_pos = limit
        exits.iloc[exit_pos] = True

    return entries, exits