import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_hist": (10, 60, "int"),
    "hold_bars": (2, 8, "int"),
    "stop_atr": (0.5, 3.0, "float"),
    "atr_period": (5, 30, "int"),
    "contraction_pct": (0.3, 0.9, "float"),
}


def indicators(df, n_hist, hold_bars, stop_atr, atr_period, contraction_pct):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    true_range = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    n_hist_int = int(round(n_hist))
    # Mediana de rango verdadero de las últimas n_hist barras EQUIVALENTES
    # del mismo corte horario (misma posición dentro del ciclo de barras del día).
    bars_per_day = max(1, int(round(24 / 2)))  # timeframe fijo de 2h -> 12 barras/dia
    slot = np.arange(len(df)) % bars_per_day
    tr_series = pd.Series(true_range.values, index=df.index)
    median_tr_same_slot = pd.Series(index=df.index, dtype=float)
    for s in np.unique(slot):
        mask = slot == s
        vals = tr_series[mask]
        med = vals.rolling(window=n_hist_int, min_periods=n_hist_int).median()
        median_tr_same_slot[mask] = med.values

    atr_period_int = int(round(atr_period))
    atr = true_range.rolling(window=atr_period_int, min_periods=atr_period_int).mean()

    contracted_threshold = median_tr_same_slot * contraction_pct
    is_contracted = true_range < contracted_threshold
    bullish_bar = close > prev_close

    out = pd.DataFrame(index=df.index)
    out["true_range"] = true_range
    out["median_tr_same_slot"] = median_tr_same_slot
    out["contracted_threshold"] = contracted_threshold
    out["is_contracted"] = is_contracted.astype(float)
    out["bullish_bar"] = bullish_bar.astype(float)
    out["atr"] = atr
    return out


def generate_signals(df, n_hist, hold_bars, stop_atr, atr_period, contraction_pct):
    ind = indicators(df, n_hist, hold_bars, stop_atr, atr_period, contraction_pct)

    close = df["close"]
    low = df["low"]

    entries = (ind["is_contracted"] > 0) & (ind["bullish_bar"] > 0)
    entries = entries.fillna(False)

    hold_bars_int = int(round(hold_bars))
    stop_atr_f = float(stop_atr)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.where(entries.values)[0]

    close_vals = close.values
    low_vals = low.values
    atr_vals = ind["atr"].values

    for i in entry_idx:
        entry_low = low_vals[i]
        entry_atr = atr_vals[i]
        if np.isnan(entry_atr):
            stop_level = -np.inf
        else:
            stop_level = entry_low - stop_atr_f * entry_atr

        time_exit_idx = min(i + hold_bars_int, n - 1)
        stop_hit_idx = None
        for j in range(i + 1, time_exit_idx + 1):
            if close_vals[j] < stop_level:
                stop_hit_idx = j
                break

        exit_idx = stop_hit_idx if stop_hit_idx is not None else time_exit_idx
        if exit_idx > i:
            exits.iloc[exit_idx] = True

    return entries, exits