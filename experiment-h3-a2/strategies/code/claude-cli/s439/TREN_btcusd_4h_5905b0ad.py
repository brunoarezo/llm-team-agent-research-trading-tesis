import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_len": (30, 220, "int"),
    "dip_atr": (0.5, 2.5, "float"),
    "giveback_atr": (1.5, 4.5, "float"),
    "atr_len": (10, 35, "int"),
}


def indicators(df, trend_len, dip_atr, giveback_atr, atr_len):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_trend = close.rolling(trend_len).mean()

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_len).mean()

    roll_max_close = close.rolling(trend_len).max()

    recent_window = max(int(trend_len / 4), 1)
    recent_max_close = close.rolling(recent_window).max()
    max_is_recent = recent_max_close >= roll_max_close

    pullback_atr = (roll_max_close - close) / atr.replace(0, np.nan)

    trend_ok = close > sma_trend
    shallow_pullback = (pullback_atr >= dip_atr) & (pullback_atr <= 2 * dip_atr)

    reentry_trigger = (close > prev_close) & (close > df["open"])

    out = pd.DataFrame(index=df.index)
    out["sma_trend"] = sma_trend
    out["atr"] = atr
    out["roll_max_close"] = roll_max_close
    out["pullback_atr"] = pullback_atr
    out["trend_ok"] = trend_ok.astype(float)
    out["max_is_recent"] = max_is_recent.astype(float)
    out["shallow_pullback"] = shallow_pullback.astype(float)
    out["reentry_trigger"] = reentry_trigger.astype(float)
    return out


def generate_signals(df, trend_len, dip_atr, giveback_atr, atr_len):
    close = df["close"]
    high = df["high"]

    ind = indicators(df, trend_len, dip_atr, giveback_atr, atr_len)

    atr = ind["atr"]
    sma_trend = ind["sma_trend"]

    long_condition = (
        (ind["trend_ok"] > 0)
        & (ind["max_is_recent"] > 0)
        & (ind["shallow_pullback"] > 0)
        & (ind["reentry_trigger"] > 0)
    )

    entries = long_condition.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    peak_high = -np.inf

    close_vals = close.values
    high_vals = high.values
    sma_vals = sma_trend.values
    atr_vals = atr.values
    entries_vals = entries.values

    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entries_vals[i]:
                in_position = True
                peak_high = high_vals[i]
        else:
            peak_high = max(peak_high, high_vals[i])

            atr_i = atr_vals[i]
            sma_i = sma_vals[i]
            close_i = close_vals[i]

            trend_broken = (not np.isnan(sma_i)) and (close_i < sma_i)

            giveback_hit = False
            if not np.isnan(atr_i):
                giveback_hit = (peak_high - close_i) > (giveback_atr * atr_i)

            if trend_broken or giveback_hit:
                exits_arr[i] = True
                in_position = False
                peak_high = -np.inf

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits