import pandas as pd
import numpy as np

PARAM_SPACE = {
    "N": (50, 200, "int"),
    "R": (0.25, 0.55, "float"),
    "X": (0.65, 0.90, "float"),
    "M": (15, 80, "int"),
}


def indicators(df, N, R, X, M):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    max_N = high.rolling(N).max()
    min_N = low.rolling(N).min()
    prev_max_N = max_N.shift(N)

    range_N = max_N - min_N
    entry_level = max_N - R * range_N
    exit_level = max_N - X * range_N

    structure_up = max_N > prev_max_N

    out = pd.DataFrame(index=df.index)
    out["max_N"] = max_N
    out["min_N"] = min_N
    out["prev_max_N"] = prev_max_N
    out["range_N"] = range_N
    out["entry_level"] = entry_level
    out["exit_level"] = exit_level
    out["structure_up"] = structure_up
    return out


def generate_signals(df, N, R, X, M):
    close = df["close"]
    ind = indicators(df, N, R, X, M)

    min_N = ind["min_N"]
    entry_level = ind["entry_level"]
    exit_level = ind["exit_level"]
    structure_up = ind["structure_up"]

    valid = ind["prev_max_N"].notna() & min_N.notna()

    entries = (
        structure_up
        & (close < entry_level)
        & (close > min_N)
        & valid
    ).fillna(False)

    exit_signal = (
        (close > exit_level) | (close < min_N)
    ).fillna(False)

    entries_idx = np.where(entries.values)[0]
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_pos = 0
    entry_pos_set = set(entries_idx.tolist())

    for i in range(len(df)):
        if in_position:
            bars_in_pos += 1
            if exit_signal.iloc[i] or bars_in_pos >= M:
                exits.iloc[i] = True
                in_position = False
                bars_in_pos = 0
        if not in_position and i in entry_pos_set:
            in_position = True
            bars_in_pos = 0

    return entries, exits