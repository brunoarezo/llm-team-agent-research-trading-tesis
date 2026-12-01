import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_filtro": (20, 120, "int"),
    "atr_n": (5, 30, "int"),
    "vol_max": (0.003, 0.02, "float"),
    "hold_bars": (6, 18, "int"),
}


def indicators(df, ma_filtro, atr_n, vol_max, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_filtro = close.rolling(ma_filtro).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n).mean()
    atr_ratio = atr / close

    is_tuesday = df.index.dayofweek == 1
    is_tuesday = pd.Series(is_tuesday, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["sma_filtro"] = sma_filtro
    out["atr"] = atr
    out["atr_ratio"] = atr_ratio
    out["is_tuesday"] = is_tuesday
    out["trend_ok"] = close > sma_filtro
    out["vol_ok"] = atr_ratio < vol_max
    return out


def generate_signals(df, ma_filtro, atr_n, vol_max, hold_bars):
    ind = indicators(df, ma_filtro, atr_n, vol_max, hold_bars)

    entries = ind["is_tuesday"] & ind["trend_ok"] & ind["vol_ok"]
    entries = entries.fillna(False)

    n = len(df)
    idx_pos = np.arange(n)
    exits = pd.Series(False, index=df.index)

    entry_positions = idx_pos[entries.values]
    exit_positions = entry_positions + hold_bars
    exit_positions = exit_positions[exit_positions < n]
    exits.iloc[exit_positions] = True

    return entries, exits