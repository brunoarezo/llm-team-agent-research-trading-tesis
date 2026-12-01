import pandas as pd
import numpy as np

PARAM_SPACE = {
    "range_bars": (4, 12, "int"),
    "atr_n": (7, 28, "int"),
    "comp_mult": (0.5, 2.0, "float"),
    "hold_bars": (4, 24, "int"),
    "tp_atr": (1.0, 5.0, "float"),
}


def _atr(df, atr_n):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(atr_n, min_periods=atr_n).mean()


def indicators(df, range_bars, atr_n, comp_mult, hold_bars, tp_atr):
    atr = _atr(df, atr_n)

    # Máximo y mínimo del bloque de `range_bars` barras cerradas
    # inmediatamente anteriores a la barra actual (no incluye la actual).
    block_high = df["high"].shift(1).rolling(range_bars, min_periods=range_bars).max()
    block_low = df["low"].shift(1).rolling(range_bars, min_periods=range_bars).min()
    block_range = block_high - block_low

    # Compresión relativa del bloque frente al ATR vigente.
    compression = block_range / atr

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["block_high"] = block_high
    out["block_low"] = block_low
    out["block_range"] = block_range
    out["compression"] = compression
    out["is_compressed"] = compression < comp_mult
    out["breakout_up"] = df["close"] > block_high
    out["tp_level"] = df["close"] + tp_atr * atr
    out["hold_bars_param"] = hold_bars
    return out


def generate_signals(df, range_bars, atr_n, comp_mult, hold_bars, tp_atr):
    ind = indicators(df, range_bars, atr_n, comp_mult, hold_bars, tp_atr)

    entries = (
        ind["is_compressed"]
        & ind["breakout_up"]
        & ind["atr"].notna()
        & ind["block_high"].notna()
    )
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_vals = df["close"].to_numpy()
    atr_vals = ind["atr"].to_numpy()

    for i in entry_idx:
        entry_price = close_vals[i]
        entry_atr = atr_vals[i]
        if np.isnan(entry_atr):
            continue
        stop_level = entry_price - 1.5 * entry_atr
        tp_level = entry_price + tp_atr * entry_atr

        exit_i = None
        max_j = min(i + hold_bars, n - 1)
        for j in range(i + 1, max_j + 1):
            c = close_vals[j]
            if c < stop_level or c > tp_level:
                exit_i = j
                break
        if exit_i is None:
            exit_i = max_j
        if exit_i > i:
            exits.iloc[exit_i] = True

    return entries, exits