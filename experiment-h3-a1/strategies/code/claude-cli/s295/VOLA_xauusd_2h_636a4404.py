import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_atr": (5, 30, "int"),
    "k_exp": (1.5, 4.0, "float"),
    "pos_cierre": (0.4, 0.8, "float"),
    "hold_bars": (2, 20, "int"),
}


def indicators(df, n_atr, k_exp, pos_cierre, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    rango = high - low

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)

    atr_prev = tr.shift(1).rolling(n_atr).mean()

    pos_en_rango = (close - low) / rango.replace(0, np.nan)

    close_pasado = close.shift(n_atr)

    out = pd.DataFrame(index=df.index)
    out["rango"] = rango
    out["atr_prev"] = atr_prev
    out["ratio_expansion"] = rango / atr_prev.replace(0, np.nan)
    out["pos_en_rango"] = pos_en_rango
    out["close_pasado"] = close_pasado
    out["tramo_bajista"] = close < close_pasado

    return out


def generate_signals(df, n_atr, k_exp, pos_cierre, hold_bars):
    ind = indicators(df, n_atr, k_exp, pos_cierre, hold_bars)

    expansion_extrema = ind["ratio_expansion"] > k_exp
    cierre_alto = ind["pos_en_rango"] > pos_cierre
    tramo_bajista = ind["tramo_bajista"]

    entries = (expansion_extrema & cierre_alto & tramo_bajista).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_high = df["high"].where(entries)
    entry_idx_positions = np.where(entries.values)[0]

    for pos in entry_idx_positions:
        target_high = df["high"].iloc[pos]
        max_exit_pos = min(pos + hold_bars, n - 1)
        exit_pos = max_exit_pos
        for j in range(pos + 1, max_exit_pos + 1):
            if df["close"].iloc[j] > target_high:
                exit_pos = j
                break
        exits.iloc[exit_pos] = True

    return entries, exits