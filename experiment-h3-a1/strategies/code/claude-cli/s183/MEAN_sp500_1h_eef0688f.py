import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (5, 30, "int"),
    "atr_n": (5, 30, "int"),
    "trend_n": (50, 300, "int"),
    "k_ext": (1.0, 3.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, ma_n, atr_n, trend_n, k_ext, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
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

    ma = close.rolling(ma_n, min_periods=ma_n).mean()
    trend_ma = close.rolling(trend_n, min_periods=trend_n).mean()

    atr_safe = atr.replace(0, np.nan)
    ext = (close - ma) / atr_safe

    entry_threshold_price = ma - k_ext * atr
    hold_max_col = pd.Series(float(hold_max), index=df.index)

    out = pd.DataFrame(
        {
            "ma": ma,
            "atr": atr,
            "trend_ma": trend_ma,
            "ext": ext,
            "entry_threshold_price": entry_threshold_price,
            "hold_max": hold_max_col,
        },
        index=df.index,
    )
    return out


def generate_signals(df, ma_n, atr_n, trend_n, k_ext, hold_max):
    ind = indicators(df, ma_n, atr_n, trend_n, k_ext, hold_max)

    close = df["close"].values
    ext = ind["ext"].values
    trend_ma = ind["trend_ma"].values
    atr = ind["atr"].values

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    k_out = k_ext * 0.3
    stop_atr_mult = 2.5

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan
    entry_bar = -1

    for i in range(1, n):
        if not in_position:
            if (
                np.isfinite(ext[i])
                and np.isfinite(trend_ma[i])
                and np.isfinite(atr[i])
                and atr[i] > 0
            ):
                cond_ext = ext[i] < -k_ext
                cond_trend = close[i] > trend_ma[i]
                cond_stabilize = close[i] > close[i - 1]
                if cond_ext and cond_trend and cond_stabilize:
                    entries[i] = True
                    in_position = True
                    entry_price = close[i]
                    entry_atr = atr[i]
                    entry_bar = i
        else:
            bars_held = i - entry_bar
            cond_normalize = np.isfinite(ext[i]) and ext[i] > -k_out
            cond_time = bars_held >= hold_max
            cond_stop = np.isfinite(entry_atr) and close[i] < entry_price - stop_atr_mult * entry_atr

            if cond_normalize or cond_time or cond_stop:
                exits[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan
                entry_bar = -1

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s