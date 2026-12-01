import pandas as pd
import numpy as np

PARAM_SPACE = {
    "fast_ma": (5, 30, "int"),
    "slow_ma": (30, 120, "int"),
    "hold_bars": (3, 20, "int"),
    "stop_atr": (1.0, 4.0, "float"),
}


def indicators(df, fast_ma, slow_ma, hold_bars, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_fast = close.rolling(fast_ma).mean()
    sma_slow = close.rolling(slow_ma).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(14).mean()

    bullish_bar = close > df["open"]
    trend_up = close > sma_slow
    pullback = close < sma_fast

    out = pd.DataFrame(
        {
            "sma_fast": sma_fast,
            "sma_slow": sma_slow,
            "atr14": atr14,
            "trend_up": trend_up.astype(float),
            "pullback": pullback.astype(float),
            "bullish_bar": bullish_bar.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, fast_ma, slow_ma, hold_bars, stop_atr):
    ind = indicators(df, fast_ma, slow_ma, hold_bars, stop_atr)
    close = df["close"]
    open_ = df["open"]

    sma_fast = ind["sma_fast"]
    sma_slow = ind["sma_slow"]
    atr14 = ind["atr14"]

    trend_up = close > sma_slow
    pullback = close < sma_fast
    bullish_bar = close > open_

    entries = trend_up & pullback & bullish_bar
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_atr = np.nan
    bars_in_trade = 0
    entry_price = np.nan
    in_position = False

    close_vals = close.values
    sma_slow_vals = sma_slow.values
    atr_vals = atr14.values
    entries_vals = entries.values

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            trend_broken = (
                not np.isnan(sma_slow_vals[i]) and close_vals[i] < sma_slow_vals[i]
            )
            ret = (close_vals[i] - entry_price) / entry_price if entry_price else 0.0
            stop_hit = (
                not np.isnan(entry_atr)
                and entry_price
                and ret < -stop_atr * (entry_atr / entry_price)
            )
            time_hit = bars_in_trade >= hold_bars

            if trend_broken or stop_hit or time_hit:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0
                entry_price = np.nan
                entry_atr = np.nan
        else:
            if entries_vals[i]:
                in_position = True
                bars_in_trade = 0
                entry_price = close_vals[i]
                entry_atr = atr_vals[i]

    return entries, exits