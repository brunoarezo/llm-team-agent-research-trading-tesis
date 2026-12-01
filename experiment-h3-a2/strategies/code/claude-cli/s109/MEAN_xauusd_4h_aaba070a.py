import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "sma_n": (10, 60, "int"),
    "k": (2, 15, "int"),
    "m": (1.0, 5.0, "float"),
    "t_prof": (0.5, 4.0, "float"),
}


def indicators(df, atr_n, sma_n, k, m, t_prof):
    high = df["high"]
    low = df["low"]
    close = df["close"]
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

    sma = close.rolling(sma_n, min_periods=sma_n).mean()

    low_min_k = low.rolling(k, min_periods=k).min()
    high_max_k = high.rolling(k, min_periods=k).max()
    range_k = (high_max_k - low_min_k).replace(0.0, np.nan)
    range_position = (close - low_min_k) / range_k

    close_k_ago = close.shift(k)
    cum_drop = close_k_ago - close
    drop_in_atr = cum_drop / atr.replace(0.0, np.nan)

    out = pd.DataFrame(
        {
            "atr": atr,
            "sma": sma,
            "low_min_k": low_min_k,
            "high_max_k": high_max_k,
            "range_position": range_position,
            "cum_drop": cum_drop,
            "drop_in_atr": drop_in_atr,
            "drop_threshold": m * atr,
            "tprof_distance": t_prof * atr,
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_n, sma_n, k, m, t_prof):
    ind = indicators(df, atr_n, sma_n, k, m, t_prof)

    close = df["close"].to_numpy(dtype=float, copy=True)
    atr = ind["atr"].to_numpy(dtype=float, copy=True)
    sma = ind["sma"].to_numpy(dtype=float, copy=True)
    range_position = ind["range_position"].to_numpy(dtype=float, copy=True)
    cum_drop = ind["cum_drop"].to_numpy(dtype=float, copy=True)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    range_pos_threshold = 0.5
    hold_max_bars = int(max(20, sma_n * 2))

    in_position = False
    entry_price = np.nan
    bars_held = 0

    for i in range(n):
        row_valid = (
            not np.isnan(atr[i])
            and not np.isnan(sma[i])
            and not np.isnan(range_position[i])
            and not np.isnan(cum_drop[i])
        )

        if not in_position:
            if row_valid:
                cond = (
                    (range_position[i] <= range_pos_threshold)
                    and (cum_drop[i] > m * atr[i])
                    and (close[i] < sma[i])
                )
                if cond:
                    entries[i] = True
                    in_position = True
                    entry_price = close[i]
                    bars_held = 0
        else:
            bars_held += 1
            trend_exit = row_valid and (close[i] > sma[i])
            take_profit = row_valid and ((close[i] - entry_price) > (t_prof * atr[i]))
            time_exit = bars_held >= hold_max_bars

            if trend_exit or take_profit or time_exit:
                exits[i] = True
                in_position = False
                entry_price = np.nan
                bars_held = 0

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s