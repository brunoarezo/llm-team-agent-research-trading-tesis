import pandas as pd
import numpy as np

PARAM_SPACE = {
    "slow_ma": (30, 120, "int"),
    "slope_lookback": (5, 30, "int"),
    "range_n": (10, 60, "int"),
    "pull_min": (0.05, 0.35, "float"),
    "pull_max": (0.45, 0.85, "float"),
}


def indicators(df, slow_ma, slope_lookback, range_n, pull_min, pull_max):
    close = df["close"]

    ma_slow = close.rolling(slow_ma).mean()
    ma_slow_prev = ma_slow.shift(slope_lookback)
    ma_slope = ma_slow - ma_slow_prev

    max_n = df["high"].rolling(range_n).max()
    min_n = df["low"].rolling(range_n).min()
    span = (max_n - min_n).replace(0, np.nan)
    pullback = (max_n - close) / span

    prior_high = max_n.shift(1)

    out = pd.DataFrame(index=df.index)
    out["ma_slow"] = ma_slow
    out["ma_slope"] = ma_slope
    out["max_n"] = max_n
    out["min_n"] = min_n
    out["pullback"] = pullback
    out["prior_high"] = prior_high
    return out


def generate_signals(df, slow_ma, slope_lookback, range_n, pull_min, pull_max):
    close = df["close"]
    ind = indicators(df, slow_ma, slope_lookback, range_n, pull_min, pull_max)

    trend_up = ind["ma_slope"] > 0
    pullback_ok = (ind["pullback"] >= pull_min) & (ind["pullback"] <= pull_max)
    turn_up = close > close.shift(1)

    entries = (trend_up & pullback_ok & turn_up).fillna(False)

    # Salida: el close supera el máximo previo a la entrada, o han pasado
    # max_hold barras. Como max_hold no es un parámetro libre adicional
    # permitido (ya usamos 5), fijamos el hold máximo a 4 * range_n barras,
    # derivado del propio parámetro range_n (no añade un parámetro nuevo).
    max_hold = range_n * 4

    n = len(df)
    entries_arr = entries.to_numpy()
    prior_high_arr = ind["prior_high"].to_numpy()
    close_arr = close.to_numpy()

    exits_arr = np.zeros(n, dtype=bool)
    in_position = False
    entry_idx = -1
    target_high = np.nan

    for i in range(n):
        if not in_position and entries_arr[i]:
            in_position = True
            entry_idx = i
            target_high = prior_high_arr[i]
            continue

        if in_position:
            reached_target = (
                not np.isnan(target_high) and close_arr[i] > target_high
            )
            timed_out = (i - entry_idx) >= max_hold
            if reached_target or timed_out:
                exits_arr[i] = True
                in_position = False
                entry_idx = -1
                target_high = np.nan

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits