import pandas as pd
import numpy as np

PARAM_SPACE = {
    "exp_pct": (0.85, 0.99, "float"),
    "trend_len": (20, 120, "int"),
    "atr_trail": (1.0, 4.0, "float"),
}

_ATR_LEN = 100
_PCT_WINDOW = 250


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def _atr(tr, length):
    return tr.ewm(alpha=1.0 / length, adjust=False, min_periods=length).mean()


def indicators(df, exp_pct, trend_len, atr_trail):
    tr = _true_range(df)
    atr100 = _atr(tr, _ATR_LEN)
    rn = tr / atr100

    rolling_p = rn.rolling(_PCT_WINDOW, min_periods=_PCT_WINDOW).quantile(exp_pct)

    sma_trend = df["close"].rolling(trend_len, min_periods=trend_len).mean()

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr100"] = atr100
    out["rn"] = rn
    out["rolling_percentile"] = rolling_p
    out["sma_trend"] = sma_trend
    out["atr_trail_level"] = atr100 * atr_trail
    return out


def generate_signals(df, exp_pct, trend_len, atr_trail):
    ind = indicators(df, exp_pct, trend_len, atr_trail)

    rn = ind["rn"]
    rolling_p = ind["rolling_percentile"]
    sma_trend = ind["sma_trend"]
    atr100 = ind["atr100"]
    close = df["close"]
    prev_close = close.shift(1)

    cond_expansion = rn >= rolling_p
    cond_momentum = close > prev_close
    cond_trend = close > sma_trend

    raw_entry = cond_expansion & cond_momentum & cond_trend
    raw_entry = raw_entry.fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    max_close_since_entry = np.nan

    close_vals = close.values
    atr_vals = atr100.values
    raw_entry_vals = raw_entry.values

    for i in range(n):
        if in_position:
            if close_vals[i] > max_close_since_entry:
                max_close_since_entry = close_vals[i]

            trail_level = max_close_since_entry - atr_trail * atr_vals[i]
            if not np.isnan(trail_level) and close_vals[i] <= trail_level:
                exits[i] = True
                in_position = False
                max_close_since_entry = np.nan
                continue

        if not in_position:
            if i > 0 and raw_entry_vals[i - 1]:
                entries[i] = True
                in_position = True
                max_close_since_entry = close_vals[i]

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits