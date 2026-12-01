import numpy as np
import pandas as pd

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),        # periodo para ATR y para el máximo de ruptura
    "rank_n": (30, 200, "int"),     # ventana larga para el percentil de vol_norm
    "pct_low": (0.05, 0.40, "float"),  # percentil inferior que define compresión
    "hold_max": (3, 40, "int"),     # barras máximas en posición
}


def indicators(df, atr_n, rank_n, pct_low, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    atr = true_range.rolling(window=atr_n, min_periods=atr_n).mean()
    vol_norm = atr / close

    def _pct_rank_last(x):
        # fracción de valores de la ventana <= al último valor (posición actual)
        last = x[-1]
        return np.mean(x <= last)

    pct_rank = vol_norm.rolling(window=rank_n, min_periods=rank_n).apply(
        _pct_rank_last, raw=True
    )
    vol_median = vol_norm.rolling(window=rank_n, min_periods=rank_n).median()

    # máximo de las atr_n barras PREVIAS (excluye la barra actual)
    breakout_level = high.rolling(window=atr_n, min_periods=atr_n).max().shift(1)

    out = pd.DataFrame(index=df.index)
    out["true_range"] = true_range
    out["atr"] = atr
    out["vol_norm"] = vol_norm
    out["pct_rank"] = pct_rank
    out["vol_median"] = vol_median
    out["breakout_level"] = breakout_level
    return out


def generate_signals(df, atr_n, rank_n, pct_low, hold_max):
    ind = indicators(df, atr_n, rank_n, pct_low, hold_max)

    vol_norm = ind["vol_norm"]
    pct_rank = ind["pct_rank"]
    vol_median = ind["vol_median"]
    breakout_level = ind["breakout_level"]

    compression = pct_rank <= pct_low
    compression_prev = compression.shift(1)
    compression_prev = compression_prev.fillna(False).astype(bool)

    raw_entry = compression_prev & (close_gt := df["close"] > breakout_level)
    raw_entry = raw_entry.fillna(False).astype(bool)

    exhaustion = vol_norm > vol_median
    exhaustion = exhaustion.fillna(False).astype(bool)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_pos = 0

    raw_entry_vals = raw_entry.to_numpy(copy=True)
    exhaustion_vals = exhaustion.to_numpy(copy=True)
    entries_vals = entries.to_numpy(copy=True)
    exits_vals = exits.to_numpy(copy=True)

    for i in range(n):
        if in_position:
            bars_in_pos += 1
            if exhaustion_vals[i] or bars_in_pos >= hold_max:
                exits_vals[i] = True
                in_position = False
                bars_in_pos = 0
        else:
            if raw_entry_vals[i]:
                entries_vals[i] = True
                in_position = True
                bars_in_pos = 0

    entries = pd.Series(entries_vals, index=df.index)
    exits = pd.Series(exits_vals, index=df.index)

    return entries, exits