import numpy as np
import pandas as pd

PARAM_SPACE = {
    "atr_corto": (3, 15, "int"),
    "atr_largo": (10, 40, "int"),
    "exp_mult": (1.05, 2.2, "float"),
    "recovery_frac": (0.5, 0.9, "float"),
    "max_bars": (5, 40, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr


def indicators(df, atr_corto, atr_largo, exp_mult, recovery_frac, max_bars):
    tr = _true_range(df)
    atr_short = tr.rolling(window=atr_corto, min_periods=atr_corto).mean()
    atr_long = tr.rolling(window=atr_largo, min_periods=atr_largo).mean()
    ratio = atr_short / atr_long

    bar_range = df["high"] - df["low"]
    safe_range = bar_range.where(bar_range > 0.0, np.nan)
    close_pos = (df["close"] - df["low"]) / safe_range

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr_short"] = atr_short
    out["atr_long"] = atr_long
    out["ratio"] = ratio
    out["close_pos"] = close_pos
    out["expansion_threshold"] = float(exp_mult)
    out["recovery_threshold"] = float(recovery_frac)
    out["max_bars"] = float(max_bars)
    return out


def generate_signals(df, atr_corto, atr_largo, exp_mult, recovery_frac, max_bars):
    ind = indicators(df, atr_corto, atr_largo, exp_mult, recovery_frac, max_bars)

    n = len(df)

    # Copias explícitas y escribibles: nunca mutar vistas de pandas/numpy.
    atr_short = np.asarray(ind["atr_short"].to_numpy(), dtype=float).copy()
    atr_long = np.asarray(ind["atr_long"].to_numpy(), dtype=float).copy()
    close_pos = np.asarray(ind["close_pos"].to_numpy(), dtype=float).copy()

    valid = ~(np.isnan(atr_short) | np.isnan(atr_long) | np.isnan(close_pos))

    expansion = np.zeros(n, dtype=bool)
    recovered = np.zeros(n, dtype=bool)
    normalized = np.zeros(n, dtype=bool)

    expansion[valid] = atr_short[valid] > (exp_mult * atr_long[valid])
    recovered[valid] = close_pos[valid] >= recovery_frac
    normalized[valid] = atr_short[valid] < atr_long[valid]

    entry_signal = expansion & recovered

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_trade = 0

    for i in range(n):
        if not in_position:
            if entry_signal[i]:
                entries[i] = True
                in_position = True
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            if normalized[i] or bars_in_trade >= max_bars:
                exits[i] = True
                in_position = False

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s