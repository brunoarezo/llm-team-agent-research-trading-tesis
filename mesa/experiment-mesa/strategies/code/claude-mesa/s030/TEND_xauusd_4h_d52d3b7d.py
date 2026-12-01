import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_fast": (6, 40, "int"),
    "n_slow": (50, 150, "int"),
    "d_max": (0.2, 1.2, "float"),
    "h": (8, 36, "int"),
}


def indicators(df, n_fast, n_slow, d_max, h):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_fast = close.rolling(n_fast).mean()
    sma_slow = close.rolling(n_slow).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(14).mean()

    sma_fast_prev6 = sma_fast.shift(6)
    sma_fast_rising = sma_fast - sma_fast_prev6

    dist_to_fast = (close - sma_fast) / atr

    out = pd.DataFrame(
        {
            "sma_fast": sma_fast,
            "sma_slow": sma_slow,
            "atr": atr,
            "sma_fast_prev6": sma_fast_prev6,
            "sma_fast_rising": sma_fast_rising,
            "dist_to_fast": dist_to_fast,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_fast, n_slow, d_max, h):
    ind = indicators(df, n_fast, n_slow, d_max, h)

    close = df["close"].to_numpy()
    sma_fast = ind["sma_fast"].to_numpy()
    sma_slow = ind["sma_slow"].to_numpy()
    atr = ind["atr"].to_numpy()
    sma_fast_rising = ind["sma_fast_rising"].to_numpy()
    dist_to_fast = ind["dist_to_fast"].to_numpy()

    if hasattr(df.index, "hour"):
        hour = df.index.hour.to_numpy()
    else:
        hour = np.zeros(len(df), dtype=int)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    warmup = max(n_fast, n_slow, 14) + 6

    in_position = False
    entry_idx = -1
    pending_exit = False

    for i in range(n):
        if i < warmup:
            continue

        valid = (
            not np.isnan(sma_fast[i])
            and not np.isnan(sma_slow[i])
            and not np.isnan(atr[i])
            and not np.isnan(sma_fast_rising[i])
            and not np.isnan(dist_to_fast[i])
            and atr[i] > 0
        )

        if in_position:
            if not pending_exit and valid:
                cond_a = close[i] < (sma_fast[i] - 1.0 * atr[i])
                cond_b = close[i] < sma_slow[i]
                cond_c = (i - entry_idx) >= h
                if cond_a or cond_b or cond_c:
                    pending_exit = True
            elif not pending_exit and not valid:
                # indicators unavailable: fall back to the max-holding rule only
                if (i - entry_idx) >= h:
                    pending_exit = True

            if pending_exit and hour[i] != 0:
                exits[i] = True
                in_position = False
                pending_exit = False
                continue

        if not in_position and valid:
            is_midnight = hour[i] == 0
            if not is_midnight:
                cond_trend_close = close[i] > sma_slow[i]
                cond_fast_above_slow = sma_fast[i] > sma_slow[i]
                cond_fast_rising = sma_fast_rising[i] > 0
                cond_no_extension = dist_to_fast[i] <= d_max

                if (
                    cond_trend_close
                    and cond_fast_above_slow
                    and cond_fast_rising
                    and cond_no_extension
                ):
                    entries[i] = True
                    in_position = True
                    entry_idx = i
                    pending_exit = False

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s