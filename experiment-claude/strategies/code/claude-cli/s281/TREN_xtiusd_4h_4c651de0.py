import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_fast": (5, 20, "int"),
    "n_slow": (30, 100, "int"),
    "pull_atr": (0.2, 2.0, "float"),
    "atr_period": (7, 21, "int"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, n_fast, n_slow, pull_atr, atr_period, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_fast = close.rolling(n_fast).mean()
    sma_slow = close.rolling(n_slow).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_period).mean()

    # máximo de las n_fast barras previas (excluye la barra actual)
    roll_high_prev = high.shift(1).rolling(n_fast).max()

    pullback_depth = roll_high_prev - low

    out = pd.DataFrame(index=df.index)
    out["sma_fast"] = sma_fast
    out["sma_slow"] = sma_slow
    out["atr"] = atr
    out["roll_high_prev"] = roll_high_prev
    out["pullback_depth"] = pullback_depth
    out["pullback_threshold"] = pull_atr * atr
    return out


def generate_signals(df, n_fast, n_slow, pull_atr, atr_period, hold_max):
    close = df["close"]
    low = df["low"]

    ind = indicators(df, n_fast, n_slow, pull_atr, atr_period, hold_max)
    sma_fast = ind["sma_fast"]
    sma_slow = ind["sma_slow"]
    roll_high_prev = ind["roll_high_prev"]
    pullback_depth = ind["pullback_depth"]
    pullback_threshold = ind["pullback_threshold"]

    prev_low = low.shift(1)
    prev_close = close.shift(1)
    prev_sma_fast = sma_fast.shift(1)

    trend_up = close > sma_slow
    pullback_touch = prev_low <= prev_sma_fast
    pullback_absorbed = prev_close >= prev_sma_fast
    enough_depth = pullback_depth.shift(1) >= pullback_threshold.shift(1)

    entries = trend_up & pullback_touch & pullback_absorbed & enough_depth
    entries = entries.fillna(False)

    # Nivel objetivo de salida: máximo de las n_fast barras previas a la entrada.
    # Se calcula una sola vez en el momento de la entrada y se mantiene fijo
    # mientras dura la posición (forward-fill desde la barra de entrada).
    target_level = roll_high_prev.where(entries).ffill()

    target_hit = close >= target_level
    trend_broken = close < sma_slow

    # Salida por tiempo: número de barras desde la última entrada (incluyendo esta),
    # usando solo información pasada/actual.
    entry_idx = pd.Series(np.where(entries.values, np.arange(len(df)), np.nan), index=df.index)
    entry_idx_ffill = entry_idx.ffill()
    bars_since_entry = pd.Series(np.arange(len(df)), index=df.index) - entry_idx_ffill
    time_exit = bars_since_entry >= hold_max

    exits = (target_hit | trend_broken | time_exit) & target_level.notna()
    exits = exits.fillna(False)

    return entries, exits