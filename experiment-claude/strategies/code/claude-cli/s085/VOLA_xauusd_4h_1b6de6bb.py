import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "k_atr": (1.0, 3.0, "float"),
    "lower_third": (0.2, 0.45, "float"),
    "hold_bars": (2, 15, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def indicators(df, atr_n, k_atr, lower_third, hold_bars):
    tr = _true_range(df)
    atr = tr.rolling(atr_n).mean()

    bar_range = df["high"] - df["low"]
    range_pos = (df["close"] - df["low"]) / bar_range.replace(0, np.nan)

    # Condiciones evaluadas sobre la barra t-1 (expansión bajista con cierre débil)
    prev_range = bar_range.shift(1)
    prev_atr = atr.shift(1)
    prev_range_pos = range_pos.shift(1)
    prev_low = df["low"].shift(1)
    prev_high = df["high"].shift(1)

    expansion_ratio = prev_range / prev_atr.replace(0, np.nan)
    is_expansion_bar = (expansion_ratio > k_atr) & (prev_range_pos < lower_third)

    # Barra actual: contracción confirmada y cierre por encima del mínimo previo
    contraction = bar_range < prev_range
    close_above_prev_low = df["close"] > prev_low

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["bar_range"] = bar_range
    out["range_pos"] = range_pos
    out["prev_range"] = prev_range
    out["prev_atr"] = prev_atr
    out["prev_range_pos"] = prev_range_pos
    out["prev_low"] = prev_low
    out["prev_high"] = prev_high
    out["expansion_ratio"] = expansion_ratio
    out["is_expansion_bar"] = is_expansion_bar.astype(float)
    out["contraction"] = contraction.astype(float)
    out["close_above_prev_low"] = close_above_prev_low.astype(float)

    return out


def generate_signals(df, atr_n, k_atr, lower_third, hold_bars):
    ind = indicators(df, atr_n, k_atr, lower_third, hold_bars)

    setup_ok = (
        ind["is_expansion_bar"].astype(bool)
        & ind["contraction"].astype(bool)
        & ind["close_above_prev_low"].astype(bool)
    )

    entries = setup_ok.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    entry_idx = np.flatnonzero(entries.to_numpy())
    prev_high_arr = ind["prev_high"].to_numpy()
    close_arr = df["close"].to_numpy()

    for i in entry_idx:
        target_time_exit = i + hold_bars
        target_high = prev_high_arr[i]
        exit_pos = None

        max_j = min(target_time_exit, n - 1)
        for j in range(i + 1, max_j + 1):
            if not np.isnan(target_high) and close_arr[j] > target_high:
                exit_pos = j
                break
        if exit_pos is None:
            exit_pos = max_j if max_j > i else None

        if exit_pos is not None:
            exits.iloc[exit_pos] = True

    return entries, exits