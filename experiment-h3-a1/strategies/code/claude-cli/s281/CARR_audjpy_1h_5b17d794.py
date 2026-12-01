import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_ma": (20, 200, "int"),
    "atr_n": (5, 30, "int"),
    "atr_mult": (1.0, 3.0, "float"),
    "hora_entrada": (0, 6, "int"),
    "hold_bars": (3, 12, "int"),
}


def indicators(df, n_ma, atr_n, atr_mult, hora_entrada, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ma = close.rolling(n_ma, min_periods=n_ma).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    atr_median = atr.rolling(100, min_periods=1).median()

    hour = df.index.hour
    in_asia_window = pd.Series(hour == hora_entrada, index=df.index)

    trend_ok = close > ma

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["atr"] = atr
    out["atr_median"] = atr_median
    out["trend_ok"] = trend_ok
    out["in_asia_window"] = in_asia_window
    return out


def generate_signals(df, n_ma, atr_n, atr_mult, hora_entrada, hold_bars):
    ind = indicators(df, n_ma, atr_n, atr_mult, hora_entrada, hold_bars)

    close = df["close"]
    ma = ind["ma"]
    atr = ind["atr"]
    atr_median = ind["atr_median"]
    in_asia_window = ind["in_asia_window"]

    prev_close = close.shift(1)
    prev_ma = ma.shift(1)
    trend_intact_prev = prev_close > prev_ma

    atr_prev = atr.shift(1)
    atr_median_prev = atr_median.shift(1)
    no_panic = atr_prev <= (atr_mult * atr_median_prev)

    entries = (
        in_asia_window
        & trend_intact_prev
        & no_panic
        & prev_close.notna()
        & prev_ma.notna()
        & atr_prev.notna()
        & atr_median_prev.notna()
    )

    n = len(df)
    idx_pos = np.arange(n)
    entry_positions = idx_pos[entries.values]

    exits = pd.Series(False, index=df.index)

    trend_break = close < ma

    for pos in entry_positions:
        time_exit_pos = pos + hold_bars
        exit_pos = None

        end_pos = min(time_exit_pos, n - 1)
        for p in range(pos + 1, end_pos + 1):
            if trend_break.iloc[p]:
                exit_pos = p
                break

        if exit_pos is None:
            exit_pos = time_exit_pos if time_exit_pos < n else n - 1

        exits.iloc[exit_pos] = True

    return entries, exits