import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (10, 60, "int"),
    "lookback_n": (60, 300, "int"),
    "compress_pct": (5.0, 40.0, "float"),
    "hold_bars": (2, 20, "int"),
}


def indicators(df, donchian_n, lookback_n, compress_pct, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    donchian_high_prev = high.rolling(donchian_n).max().shift(1)
    donchian_low_prev = low.rolling(donchian_n).min().shift(1)
    donchian_ma = close.rolling(donchian_n).mean()

    range_width = donchian_high_prev - donchian_low_prev
    rel_width = range_width / close.shift(1)

    rel_width_rank = rel_width.rolling(lookback_n).apply(
        lambda x: (x < x[-1]).sum() / (len(x) - 1) * 100 if len(x) > 1 else np.nan,
        raw=True,
    )

    out = pd.DataFrame(index=df.index)
    out["donchian_high_prev"] = donchian_high_prev
    out["donchian_low_prev"] = donchian_low_prev
    out["donchian_ma"] = donchian_ma
    out["rel_width"] = rel_width
    out["rel_width_rank"] = rel_width_rank
    return out


def generate_signals(df, donchian_n, lookback_n, compress_pct, hold_bars):
    ind = indicators(df, donchian_n, lookback_n, compress_pct, hold_bars)
    close = df["close"]

    was_compressed = ind["rel_width_rank"].shift(1) <= compress_pct
    breakout = close > ind["donchian_high_prev"]

    entries = breakout & was_compressed
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    below_ma = (close < ind["donchian_ma"]).to_numpy()

    for i in entry_idx:
        exit_i = min(i + hold_bars, n - 1)
        stop_i = None
        for j in range(i + 1, exit_i + 1):
            if below_ma[j]:
                stop_i = j
                break
        final_i = stop_i if stop_i is not None else exit_i
        exits.iloc[final_i] = True

    return entries, exits