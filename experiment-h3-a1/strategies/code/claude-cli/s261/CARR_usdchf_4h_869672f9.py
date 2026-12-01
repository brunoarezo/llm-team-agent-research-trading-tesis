import pandas as pd
import numpy as np

PARAM_SPACE = {
    "sma_n": (10, 60, "int"),
    "look_n": (5, 40, "int"),
    "pull_atr": (0.5, 3.0, "float"),
    "hold_bars": (3, 30, "int"),
}


def indicators(df, sma_n, look_n, pull_atr, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma = close.rolling(sma_n).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(14).mean()

    close_shift1 = close.shift(1)
    close_shift2 = close.shift(2)

    # Máximo de las look_n barras anteriores a la barra previa (t-1),
    # es decir, excluye t-1 y t para que el retroceso no sea trivialmente 0.
    max_prior = close.shift(2).rolling(look_n).max()

    pullback = max_prior - close_shift1

    out = pd.DataFrame(
        {
            "sma": sma,
            "atr": atr,
            "close_shift1": close_shift1,
            "close_shift2": close_shift2,
            "max_prior": max_prior,
            "pullback": pullback,
        },
        index=df.index,
    )
    return out


def generate_signals(df, sma_n, look_n, pull_atr, hold_bars):
    close = df["close"]
    ind = indicators(df, sma_n, look_n, pull_atr, hold_bars)

    sma = ind["sma"]
    atr = ind["atr"]
    close_shift1 = ind["close_shift1"]
    close_shift2 = ind["close_shift2"]
    max_prior = ind["max_prior"]
    pullback = ind["pullback"]

    # (a) estructura de carry vigente
    cond_a = close > sma

    # (b) retroceso somero pero real: entre 0.3 y pull_atr veces el ATR(14)
    cond_b = (pullback >= 0.3 * atr) & (pullback <= pull_atr * atr)

    # (c) primer signo de reanudación
    cond_c = close_shift1 > close_shift2

    entries = (cond_a & cond_b & cond_c).fillna(False)

    n = len(df)
    idx_arr = np.arange(n)

    # barras desde la última entrada
    entry_idx_raw = np.where(entries.values, idx_arr, np.nan)
    entry_idx = pd.Series(entry_idx_raw, index=df.index).ffill()
    entry_idx_filled = entry_idx.fillna(-1e9).values
    bars_since_entry = idx_arr - entry_idx_filled
    exit_hold = bars_since_entry >= hold_bars

    # objetivo alcanzado: close supera el máximo previo a la entrada
    target_raw = max_prior.where(entries)
    target_ffill = target_raw.ffill()
    exit_target = (close > target_ffill).fillna(False)

    # estructura de carry rota
    exit_break = (close < sma).fillna(False)

    exits = pd.Series(exit_hold, index=df.index) | exit_target | exit_break
    exits = exits.fillna(False)

    return entries, exits