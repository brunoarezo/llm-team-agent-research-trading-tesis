import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_bajistas": (2, 6, "int"),
    "ratio_rango": (0.4, 1.2, "float"),
    "n_atr": (5, 30, "int"),
    "n_tendencia": (10, 60, "int"),
    "hold_max": (2, 12, "int"),
}


def indicators(df, n_bajistas, ratio_rango, n_atr, n_tendencia, hold_max):
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # True Range y ATR (solo información pasada, incluye barra actual)
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=n_atr, min_periods=n_atr).mean()

    # Barra bajista: cierre por debajo de la apertura
    bearish = (close < open_).astype(int)
    # Conteo de barras bajistas consecutivas terminando en la barra actual
    bearish_streak = bearish.groupby((bearish != bearish.shift(1)).cumsum()).cumsum()
    bearish_streak = bearish_streak.where(bearish == 1, 0)

    # Rango (high-low) de cada barra y su media sobre las últimas n_bajistas barras
    bar_range = high - low
    avg_range_n = bar_range.rolling(window=n_bajistas, min_periods=n_bajistas).mean()

    # Media móvil de tendencia
    sma_tendencia = close.rolling(window=n_tendencia, min_periods=n_tendencia).mean()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["bearish_streak"] = bearish_streak
    out["avg_range_n"] = avg_range_n
    out["range_ratio"] = avg_range_n / atr
    out["sma_tendencia"] = sma_tendencia
    out["entry_target"] = close + 0.5 * atr
    return out


def generate_signals(df, n_bajistas, ratio_rango, n_atr, n_tendencia, hold_max):
    open_ = df["open"]
    close = df["close"]

    ind = indicators(df, n_bajistas, ratio_rango, n_atr, n_tendencia, hold_max)

    seq_bajista = ind["bearish_streak"] >= n_bajistas
    rango_contenido = ind["range_ratio"] < ratio_rango
    tendencia_alcista = close > ind["sma_tendencia"]

    entries = seq_bajista & rango_contenido & tendencia_alcista
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_target = ind["entry_target"]
    in_position = False
    entry_idx = -1
    entry_target_price = np.nan

    close_vals = close.values
    open_vals = open_.values
    target_vals = entry_target.values
    entries_vals = entries.values

    for i in range(n):
        if not in_position:
            if entries_vals[i]:
                in_position = True
                entry_idx = i
                entry_target_price = target_vals[i]
        else:
            bars_held = i - entry_idx
            hit_target = close_vals[i] > (open_vals[entry_idx] + (target_vals[entry_idx] - close_vals[entry_idx]) * 0 + (target_vals[entry_idx] - close_vals[entry_idx])) if False else close_vals[i] >= entry_target_price
            if hit_target or bars_held >= hold_max:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_target_price = np.nan

    return entries, exits