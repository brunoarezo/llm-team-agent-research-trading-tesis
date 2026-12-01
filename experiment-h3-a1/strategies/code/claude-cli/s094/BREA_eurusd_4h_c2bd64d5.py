import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "atr_n": (7, 28, "int"),
    "rank_n": (40, 150, "int"),
    "comp_pct": (15.0, 45.0, "float"),
    "donchian_n": (10, 55, "int"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, atr_n, rank_n, comp_pct, donchian_n, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.ewm(alpha=1.0 / atr_n, min_periods=atr_n, adjust=False).mean()

    atr_n_int = int(rank_n)
    atr_percentile_rank = atr.rolling(window=atr_n_int, min_periods=atr_n_int).apply(
        lambda x: (x < x[-1]).sum() / len(x) * 100.0, raw=True
    )

    donchian_high_excl = high.shift(1).rolling(window=int(donchian_n), min_periods=int(donchian_n)).max()
    donchian_low_excl = low.shift(1).rolling(window=int(donchian_n), min_periods=int(donchian_n)).min()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_percentile_rank"] = atr_percentile_rank
    out["donchian_high_excl"] = donchian_high_excl
    out["donchian_low_excl"] = donchian_low_excl
    out["is_compressed"] = atr_percentile_rank <= comp_pct
    return out


def generate_signals(df, atr_n, rank_n, comp_pct, donchian_n, hold_max):
    ind = indicators(df, atr_n, rank_n, comp_pct, donchian_n, hold_max)
    close = df["close"]

    valid = ind["atr_percentile_rank"].notna() & ind["donchian_high_excl"].notna()

    breakout_up = close > ind["donchian_high_excl"]
    entries_raw = valid & ind["is_compressed"] & breakout_up

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_since_entry = 0
    hold_max_int = int(hold_max)

    donchian_low_vals = ind["donchian_low_excl"].to_numpy()
    close_vals = close.to_numpy()
    entries_raw_vals = entries_raw.to_numpy()
    donchian_low_valid = ind["donchian_low_excl"].notna().to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entries_raw_vals[i]:
                entries_arr[i] = True
                in_position = True
                bars_since_entry = 0
        else:
            bars_since_entry += 1
            time_exit = bars_since_entry >= hold_max_int
            stop_exit = donchian_low_valid[i] and (close_vals[i] < donchian_low_vals[i])
            if stop_exit or time_exit:
                exits_arr[i] = True
                in_position = False
                bars_since_entry = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits