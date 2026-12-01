import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n": (5, 30, "int"),
    "k": (1.0, 3.0, "float"),
    "q": (0.1, 0.5, "float"),
    "h": (3, 20, "int"),
}


def indicators(df, n, k, q, h):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)
    true_range = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    # Media del rango verdadero de las n barras PREVIAS a la actual (sin incluirla).
    atr_avg_prev = true_range.rolling(n).mean().shift(1)
    range_ratio = true_range / atr_avg_prev.replace(0, np.nan)

    bar_range = high - low
    close_pos = (close - low) / bar_range.replace(0, np.nan)
    range_midpoint = low + bar_range / 2.0

    close_n_ago = close.shift(n)
    sma_close = close.rolling(n).mean()

    out = pd.DataFrame(
        {
            "true_range": true_range,
            "atr_avg_prev": atr_avg_prev,
            "range_ratio": range_ratio,
            "bar_range": bar_range,
            "close_pos": close_pos,
            "range_midpoint": range_midpoint,
            "close_n_ago": close_n_ago,
            "sma_close": sma_close,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n, k, q, h):
    ind = indicators(df, n, k, q, h)
    close = df["close"]

    cond_expansion = ind["range_ratio"] > k
    cond_close_pos = ind["close_pos"] < q
    cond_lower_close = close < ind["close_n_ago"]

    raw_entry = (cond_expansion & cond_close_pos & cond_lower_close).fillna(False)

    n_bars = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entry_flags = raw_entry.to_numpy()
    close_arr = close.to_numpy(dtype=float)
    sma_arr = ind["sma_close"].to_numpy(dtype=float)
    midpoint_arr = ind["range_midpoint"].to_numpy(dtype=float)

    in_position = False
    entry_midpoint = np.nan
    bars_since_entry = 0

    for i in range(n_bars):
        if in_position:
            bars_since_entry += 1
            exit_now = False

            c = close_arr[i]
            if not np.isnan(c):
                if not np.isnan(entry_midpoint) and c >= entry_midpoint:
                    exit_now = True
                elif not np.isnan(sma_arr[i]) and c > sma_arr[i]:
                    exit_now = True

            if not exit_now and bars_since_entry >= h:
                exit_now = True

            if exit_now:
                exits.iloc[i] = True
                in_position = False
                entry_midpoint = np.nan
                bars_since_entry = 0
        else:
            if entry_flags[i]:
                entries.iloc[i] = True
                in_position = True
                entry_midpoint = midpoint_arr[i]
                bars_since_entry = 0

    return entries, exits