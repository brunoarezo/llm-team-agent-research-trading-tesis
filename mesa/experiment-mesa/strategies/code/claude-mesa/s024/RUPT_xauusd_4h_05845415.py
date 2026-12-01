import pandas as pd
import numpy as np

PARAM_SPACE = {
    "comp_thr": (0.6, 0.98, "float"),
    "buf_atr": (0.1, 0.6, "float"),
    "k": (4, 10, "int"),
    "hold_bars": (2, 8, "int"),
}


def indicators(df, comp_thr, buf_atr, k, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    rng = high - low

    # H: maximo de los high de las k barras inmediatamente anteriores (excluye la actual)
    block_high = high.rolling(window=k).max().shift(1)

    # R: media de (high-low) de las k barras inmediatamente anteriores (excluye la actual)
    block_range_mean = rng.rolling(window=k).mean().shift(1)

    # A: media de (high-low) de las ultimas 100 barras cerradas hasta la actual inclusive
    atr_norm = rng.rolling(window=100).mean()

    comp_ratio = block_range_mean / atr_norm
    breakout_margin = close - (block_high + buf_atr * atr_norm)

    hour = df.index.hour

    out = pd.DataFrame(index=df.index)
    out["block_high"] = block_high
    out["block_range_mean"] = block_range_mean
    out["atr_norm"] = atr_norm
    out["comp_ratio"] = comp_ratio
    out["breakout_margin"] = breakout_margin
    out["hour"] = hour
    return out


def generate_signals(df, comp_thr, buf_atr, k, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    rng = high - low

    block_high = high.rolling(window=k).max().shift(1)
    block_range_mean = rng.rolling(window=k).mean().shift(1)
    atr_norm = rng.rolling(window=100).mean()

    hour = df.index.hour
    decision_hour_mask = (hour == 12) | (hour == 16)

    has_block = block_high.notna() & block_range_mean.notna()
    is_compressed = block_range_mean <= (comp_thr * atr_norm)
    conquers_top = close > (block_high + buf_atr * atr_norm)

    valid = has_block & atr_norm.notna()

    raw_entry = decision_hour_mask & valid & is_compressed & conquers_top
    raw_entry = raw_entry.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    # tope endogeno: tenencia efectiva = min(hold_bars, k, 8), minimo 2
    effective_hold = max(2, min(hold_bars, k, 8))

    in_position = False
    entry_pos = -1

    raw_entry_vals = raw_entry.values
    hour_vals = hour.values

    for i in range(n):
        if not in_position:
            if raw_entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_pos = i
        else:
            exit_pos = entry_pos + effective_hold
            if exit_pos <= entry_pos:
                exit_pos = entry_pos + 1
            # la salida se evalua desde la barra siguiente a la de entrada, nunca la misma
            if exit_pos <= i:
                exit_pos = i
            if i == exit_pos and i > entry_pos:
                if hour_vals[i] == 0:
                    if i + 1 < n:
                        exits.iloc[i + 1] = True
                        in_position = False
                    else:
                        exits.iloc[i] = True
                        in_position = False
                else:
                    exits.iloc[i] = True
                    in_position = False
            elif i == n - 1 and in_position:
                exits.iloc[i] = True
                in_position = False

    return entries, exits