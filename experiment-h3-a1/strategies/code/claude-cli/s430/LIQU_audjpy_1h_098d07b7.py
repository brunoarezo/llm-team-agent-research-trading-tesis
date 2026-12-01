import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_len": (10, 80, "int"),
    "drop_atr": (1.0, 3.5, "float"),
    "wick_min": (0.2, 0.6, "float"),
    "hold_bars": (3, 36, "int"),
}


def indicators(df, ma_len, drop_atr, wick_min, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma = close.rolling(ma_len, min_periods=ma_len).mean()

    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(14, min_periods=14).mean()

    dist_atr = (sma - close) / atr.replace(0, np.nan)

    rng = (high - low).replace(0, np.nan)
    wick_ratio = (close - low) / rng

    out = pd.DataFrame(
        {
            "sma": sma,
            "atr": atr,
            "dist_atr": dist_atr,
            "wick_ratio": wick_ratio,
        },
        index=df.index,
    )
    return out


def generate_signals(df, ma_len, drop_atr, wick_min, hold_bars):
    ind = indicators(df, ma_len, drop_atr, wick_min, hold_bars)
    close = df["close"]

    raw_entry = (ind["dist_atr"] > drop_atr) & (ind["wick_ratio"] > wick_min)
    raw_entry = raw_entry.fillna(False)

    # Entrada en la apertura de la barra siguiente al cierre de la señal.
    entries = raw_entry.shift(1, fill_value=False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    sma_vals = ind["sma"].to_numpy()
    close_vals = close.to_numpy()
    entries_vals = entries.to_numpy()

    for i in range(n):
        if not in_position:
            if entries_vals[i]:
                in_position = True
                entry_idx = i
        else:
            reverted = (not np.isnan(sma_vals[i])) and (close_vals[i] >= sma_vals[i])
            timed_out = (i - entry_idx) >= hold_bars
            if reverted or timed_out:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1

    return entries, exits