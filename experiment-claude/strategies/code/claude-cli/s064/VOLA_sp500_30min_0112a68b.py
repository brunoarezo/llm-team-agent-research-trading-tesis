import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (100, 400, "int"),
    "pct_threshold": (10.0, 35.0, "float"),
    "trend_ma": (50, 200, "int"),
    "hold_bars": (4, 16, "int"),
}


def indicators(df, lookback, pct_threshold, trend_ma, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    lookback_i = int(lookback)
    trend_ma_i = int(trend_ma)
    min_p = 5

    tr_rank_pct = tr.rolling(lookback_i, min_periods=min_p).apply(
        lambda x: (x < x[-1]).sum() / len(x) * 100.0, raw=True
    )

    ma_trend = close.rolling(trend_ma_i, min_periods=trend_ma_i).mean()

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["tr_percentile"] = tr_rank_pct
    out["ma_trend"] = ma_trend
    out["above_trend"] = close > ma_trend
    return out


def generate_signals(df, lookback, pct_threshold, trend_ma, hold_bars):
    ind = indicators(df, lookback, pct_threshold, trend_ma, hold_bars)

    tr_percentile = ind["tr_percentile"]
    above_trend = ind["above_trend"]

    compressed = tr_percentile <= float(pct_threshold)
    valid = tr_percentile.notna() & ind["ma_trend"].notna()

    entries = compressed & above_trend & valid
    entries = entries.fillna(False)

    hold_bars_i = int(hold_bars)
    n = len(df)
    low = df["low"]
    close = df["close"]

    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    low_arr = low.to_numpy()
    close_arr = close.to_numpy()

    for i in entry_idx:
        entry_low = low_arr[i]
        time_exit = min(i + hold_bars_i, n - 1)
        exit_pos = None
        # scan forward from the bar after entry for structural stop breach
        for j in range(i + 1, time_exit + 1):
            if close_arr[j] < entry_low:
                exit_pos = j
                break
        if exit_pos is None:
            exit_pos = time_exit
        exits.iloc[exit_pos] = True

    return entries, exits