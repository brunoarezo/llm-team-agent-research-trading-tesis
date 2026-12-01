import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "k": (0.3, 2.5, "float"),
    "ma_n": (5, 60, "int"),
    "hold_bars": (1, 6, "int"),
}


def indicators(df, atr_n, k, ma_n, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    bar_return = close - close.shift(1)
    ma = close.rolling(ma_n, min_periods=ma_n).mean()

    upper_band = k * atr
    lower_band = -k * atr

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["bar_return"] = bar_return
    out["ma"] = ma
    out["upper_band"] = upper_band
    out["lower_band"] = lower_band
    out["not_overextended"] = (bar_return <= upper_band) & (bar_return >= lower_band)
    out["above_ma"] = close > ma
    return out


def generate_signals(df, atr_n, k, ma_n, hold_bars):
    ind = indicators(df, atr_n, k, ma_n, hold_bars)

    valid = ind["atr"].notna() & ind["ma"].notna() & ind["bar_return"].notna()

    entries_raw = valid & ind["not_overextended"] & ind["above_ma"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entry_positions = np.flatnonzero(entries_raw.to_numpy())

    for pos in entry_positions:
        exit_pos = pos + hold_bars
        if exit_pos < n:
            entries.iloc[pos] = True
            exits.iloc[exit_pos] = True
        # si no hay barras suficientes tras la entrada, se descarta la señal
        # (no hay forma de cerrarla dentro de los datos disponibles)

    return entries, exits