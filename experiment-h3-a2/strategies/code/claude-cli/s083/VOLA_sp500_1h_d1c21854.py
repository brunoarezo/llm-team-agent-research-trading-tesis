import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "atr_n": (7, 30, "int"),
    "ma_n": (10, 60, "int"),
    "range_mult": (0.8, 2.5, "float"),
    "drop_k": (0.3, 2.5, "float"),
    "target_k": (0.5, 3.0, "float"),
}


def _atr(df, n):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(n, min_periods=n).mean()


def indicators(df, atr_n, ma_n, range_mult, drop_k, target_k):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    atr = _atr(df, atr_n)
    sma = close.rolling(ma_n, min_periods=ma_n).mean()
    ma_short_n = max(2, ma_n // 3)
    sma_short = close.rolling(ma_short_n, min_periods=ma_short_n).mean()

    bar_range = high - low
    range_prev = bar_range.shift(1)

    down_2 = (close < close.shift(1)) & (close.shift(1) < close.shift(2))
    range_expansion_prev = range_prev > (range_mult * atr)
    range_contraction_now = bar_range < range_prev
    below_ma_threshold = close < (sma - drop_k * atr)

    setup = down_2 & range_expansion_prev & range_contraction_now & below_ma_threshold

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["sma"] = sma
    out["sma_short"] = sma_short
    out["bar_range"] = bar_range
    out["range_prev"] = range_prev
    out["down_2"] = down_2.astype(float)
    out["range_expansion_prev"] = range_expansion_prev.astype(float)
    out["range_contraction_now"] = range_contraction_now.astype(float)
    out["below_ma_threshold"] = below_ma_threshold.astype(float)
    out["setup"] = setup.astype(float)
    out["target_level"] = close + target_k * atr
    return out


def generate_signals(df, atr_n, ma_n, range_mult, drop_k, target_k):
    close = df["close"]

    ind = indicators(df, atr_n, ma_n, range_mult, drop_k, target_k)
    setup = ind["setup"].astype(bool)

    # Entrada en la apertura de la barra siguiente al patrón confirmado en t.
    entries = setup.shift(1, fill_value=False)

    sma_short = ind["sma_short"]
    atr = ind["atr"]

    n = len(df)
    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    sma_short_arr = sma_short.to_numpy()
    atr_arr = atr.to_numpy()

    exits_arr = np.zeros(n, dtype=bool)

    hold_max = max(5, ma_n)  # límite de barras en posición, ligado a ma_n (no un parámetro libre nuevo)

    in_pos = False
    entry_price = np.nan
    bars_held = 0

    for i in range(n):
        if in_pos:
            bars_held += 1
            c = close_arr[i]
            sma_s = sma_short_arr[i]
            a = atr_arr[i]

            exit_by_ma = (not math.isnan(sma_s)) and (c >= sma_s)
            exit_by_target = (
                not math.isnan(a) and not math.isnan(entry_price)
                and (c - entry_price) >= target_k * a
            )
            exit_by_time = bars_held >= hold_max

            if exit_by_ma or exit_by_target or exit_by_time:
                exits_arr[i] = True
                in_pos = False
                entry_price = np.nan
                bars_held = 0
        else:
            if entries_arr[i]:
                in_pos = True
                entry_price = close_arr[i]
                bars_held = 0

    exits = pd.Series(exits_arr, index=df.index)
    entries = pd.Series(entries_arr, index=df.index)

    return entries, exits