import pandas as pd
import numpy as np

PARAM_SPACE = {
    "sma_fast": (5, 20, "int"),
    "sma_slow": (30, 100, "int"),
    "pullback_atr": (0.5, 3.0, "float"),
    "atr_period": (7, 25, "int"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, sma_fast, sma_slow, pullback_atr, atr_period, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_fast_v = close.rolling(sma_fast).mean()
    sma_slow_v = close.rolling(sma_slow).mean()

    sma_slow_prev = sma_slow_v.shift(sma_slow)
    slope_up = sma_slow_v > sma_slow_prev

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_period).mean()

    rolling_high_slow = high.rolling(sma_slow).max()
    rolling_high_fast = high.rolling(sma_fast).max()

    pullback_from_high = rolling_high_slow - close
    pullback_threshold = pullback_atr * atr

    out = pd.DataFrame(index=df.index)
    out["sma_fast"] = sma_fast_v
    out["sma_slow"] = sma_slow_v
    out["sma_slow_prev"] = sma_slow_prev
    out["slope_up"] = slope_up
    out["atr"] = atr
    out["rolling_high_slow"] = rolling_high_slow
    out["rolling_high_fast"] = rolling_high_fast
    out["pullback_from_high"] = pullback_from_high
    out["pullback_threshold"] = pullback_threshold
    out["close_above_slow"] = close > sma_slow_v
    out["close_below_fast"] = close < sma_fast_v

    return out


def generate_signals(df, sma_fast, sma_slow, pullback_atr, atr_period, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_fast_v = close.rolling(sma_fast).mean()
    sma_slow_v = close.rolling(sma_slow).mean()
    sma_slow_prev = sma_slow_v.shift(sma_slow)
    slope_up = sma_slow_v > sma_slow_prev

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_period).mean()

    rolling_high_slow = high.rolling(sma_slow).max()
    rolling_high_fast = high.rolling(sma_fast).max()

    close_above_slow = close > sma_slow_v
    close_below_fast = close < sma_fast_v
    pullback_from_high = rolling_high_slow - close
    shallow_pullback = pullback_from_high < (pullback_atr * atr)

    # Usamos solo barras ya cerradas: todas las series anteriores están
    # construidas con rolling/shift sobre close/high/low, sin mirar al futuro.
    raw_entry = (
        slope_up
        & close_above_slow
        & close_below_fast
        & shallow_pullback
    )

    valid = (
        sma_fast_v.notna()
        & sma_slow_v.notna()
        & sma_slow_prev.notna()
        & atr.notna()
        & rolling_high_slow.notna()
    )

    entries = raw_entry & valid
    entries = entries.fillna(False)

    continuation_exit = close > rolling_high_fast.shift(1).fillna(np.inf)
    structure_break_exit = close < sma_slow_v

    exits_signal = (continuation_exit | structure_break_exit) & valid
    exits_signal = exits_signal.fillna(False)

    # Salida adicional por tiempo máximo en posición (hold_max barras),
    # calculada iterando el estado de la posición sin usar información futura.
    n = len(df)
    entries_arr = entries.to_numpy()
    exits_arr = exits_signal.to_numpy()
    final_exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_pos = 0

    for i in range(n):
        if in_position:
            bars_in_pos += 1
            if exits_arr[i] or bars_in_pos >= hold_max:
                final_exits[i] = True
                in_position = False
                bars_in_pos = 0
        else:
            if entries_arr[i]:
                in_position = True
                bars_in_pos = 0

    exits = pd.Series(final_exits, index=df.index)

    return entries, exits