import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_atr": (8, 40, "int"),
    "n_ref": (100, 500, "int"),
    "pct_low": (0.10, 0.40, "float"),
    "pct_high": (0.60, 0.95, "float"),
    "hold_max": (10, 80, "int"),
}


def indicators(df, n_atr, n_ref, pct_low, pct_high, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    n_atr_i = int(n_atr)
    n_ref_i = int(n_ref)

    rng = (high - low)
    atr_n = rng.rolling(n_atr_i).mean()

    sma_n = close.rolling(n_atr_i).mean()

    # percentil rolling del atr_n dentro de la ventana de referencia,
    # usando solo información ya cerrada (shift(1) sobre atr_n)
    atr_shifted = atr_n.shift(1)

    def _rolling_rank(x):
        if np.isnan(x[-1]):
            return np.nan
        valid = x[~np.isnan(x)]
        if len(valid) == 0:
            return np.nan
        return (valid <= x[-1]).mean()

    atr_pctl = atr_shifted.rolling(n_ref_i, min_periods=max(10, n_atr_i)).apply(
        _rolling_rank, raw=True
    )

    low_prev = low.shift(1)
    low_prev2 = low.shift(2)
    close_prev = close.shift(1)
    sma_prev = sma_n.shift(1)

    min_low_n = low.rolling(n_atr_i).min()
    min_low_n_prev = min_low_n.shift(1)

    out = pd.DataFrame(index=df.index)
    out["atr_n"] = atr_n
    out["atr_pctl"] = atr_pctl
    out["sma_n"] = sma_n
    out["min_low_n"] = min_low_n
    out["low_prev"] = low_prev
    out["low_prev2"] = low_prev2
    out["close_prev"] = close_prev
    out["sma_prev"] = sma_prev
    out["min_low_n_prev"] = min_low_n_prev
    out["pct_low_level"] = pct_low
    out["pct_high_level"] = pct_high
    return out


def generate_signals(df, n_atr, n_ref, pct_low, pct_high, hold_max):
    ind = indicators(df, n_atr, n_ref, pct_low, pct_high, hold_max)

    atr_pctl_prev = ind["atr_pctl"].shift(1)
    low_prev = ind["low_prev"]
    low_prev2 = ind["low_prev2"]
    close_prev = ind["close_prev"]
    sma_prev = ind["sma_prev"]
    min_low_n_prev = ind["min_low_n_prev"]

    cond_low_vol = atr_pctl_prev < pct_low
    cond_higher_low = low_prev > low_prev2
    cond_above_sma = close_prev > sma_prev

    entries = cond_low_vol & cond_higher_low & cond_above_sma
    entries = entries.fillna(False)

    cond_vol_spike = atr_pctl_prev > pct_high
    cond_break_low = close_prev < min_low_n_prev

    exits_signal = (cond_vol_spike | cond_break_low).fillna(False)

    # Salida temporal: hold_max barras tras cada entrada, calculada
    # de forma vectorizada mediante conteo de barras desde la última entrada.
    entry_idx = pd.Series(np.where(entries.values, np.arange(len(entries)), np.nan),
                           index=entries.index)
    last_entry_idx = entry_idx.ffill()
    bar_pos = pd.Series(np.arange(len(entries)), index=entries.index)
    bars_since_entry = bar_pos - last_entry_idx
    cond_hold_max = (bars_since_entry >= hold_max) & last_entry_idx.notna()

    exits = (exits_signal | cond_hold_max).fillna(False)

    return entries.astype(bool), exits.astype(bool)