import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_fast": (5, 30, "int"),
    "ma_slow": (30, 100, "int"),
    "atr_len": (5, 30, "int"),
    "atr_mult": (0.5, 2.5, "float"),
    "hold_max": (10, 80, "int"),
}


def indicators(df, ma_fast, ma_slow, atr_len, atr_mult, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_fast = close.rolling(ma_fast).mean()
    sma_slow = close.rolling(ma_slow).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_len).mean()

    true_range = high - low

    out = pd.DataFrame(index=df.index)
    out["sma_fast"] = sma_fast
    out["sma_slow"] = sma_slow
    out["atr"] = atr
    out["true_range"] = true_range
    out["carry_structure_up"] = sma_fast > sma_slow
    out["pullback_shallow"] = (close < sma_fast) & (close > sma_slow)
    out["panic_filter_ok"] = true_range <= (atr_mult * atr)

    return out


def generate_signals(df, ma_fast, ma_slow, atr_len, atr_mult, hold_max):
    close = df["close"]

    ind = indicators(df, ma_fast, ma_slow, atr_len, atr_mult, hold_max)

    sma_fast = ind["sma_fast"]
    sma_slow = ind["sma_slow"]

    # Todo evaluado sobre la barra previa ya cerrada
    structure_up_prev = ind["carry_structure_up"].shift(1)
    pullback_prev = ind["pullback_shallow"].shift(1)
    panic_ok_prev = ind["panic_filter_ok"].shift(1)

    entries = (structure_up_prev & pullback_prev & panic_ok_prev).fillna(False)

    exit_resolved = close > sma_fast
    exit_broken = close < sma_slow

    exits = (exit_resolved | exit_broken).fillna(False)

    # Tope duro de barras desde la entrada
    n = len(df)
    entries_arr = entries.to_numpy()
    exits_arr = exits.to_numpy()
    final_exits = exits_arr.copy()

    in_position = False
    bars_in_position = 0

    for i in range(n):
        if in_position:
            bars_in_position += 1
            if exits_arr[i]:
                in_position = False
                bars_in_position = 0
            elif bars_in_position >= hold_max:
                final_exits[i] = True
                in_position = False
                bars_in_position = 0
        else:
            if entries_arr[i]:
                in_position = True
                bars_in_position = 0

    exits = pd.Series(final_exits, index=df.index)

    return entries, exits