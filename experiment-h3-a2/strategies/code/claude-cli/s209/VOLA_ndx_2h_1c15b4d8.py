import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "atr_mult": (1.2, 3.0, "float"),
    "trend_n": (30, 150, "int"),
    "hold_max": (3, 20, "int"),
    "stop_atr_mult": (0.2, 1.5, "float"),
}


def indicators(df, atr_n, atr_mult, trend_n, hold_max, stop_atr_mult):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(atr_n).mean()
    atr_prev = atr.shift(1)

    true_range_ratio = tr / atr_prev

    bar_range = (high - low).replace(0, np.nan)
    close_pos_in_range = (close - low) / bar_range

    sma_trend = close.rolling(trend_n).mean()

    is_bearish = close < open_
    lower_third = close_pos_in_range <= (1.0 / 3.0)
    range_expansion = true_range_ratio > atr_mult
    trend_intact = close > sma_trend

    capitulation_signal = (
        range_expansion.fillna(False)
        & is_bearish
        & lower_third.fillna(False)
        & trend_intact
    )

    stop_level = low - stop_atr_mult * atr_prev

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr"] = atr
    out["atr_prev"] = atr_prev
    out["true_range_ratio"] = true_range_ratio
    out["close_pos_in_range"] = close_pos_in_range
    out["sma_trend"] = sma_trend
    out["is_bearish"] = is_bearish.astype(float)
    out["lower_third"] = lower_third.astype(float)
    out["range_expansion"] = range_expansion.astype(float)
    out["trend_intact"] = trend_intact.astype(float)
    out["capitulation_signal"] = capitulation_signal.astype(float)
    out["stop_level"] = stop_level
    out["signal_high"] = high
    out["signal_low"] = low

    return out


def generate_signals(df, atr_n, atr_mult, trend_n, hold_max, stop_atr_mult):
    ind = indicators(df, atr_n, atr_mult, trend_n, hold_max, stop_atr_mult)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close = df["close"].values
    high = df["high"].values

    signal = ind["capitulation_signal"].values.astype(bool)
    stop_level = ind["stop_level"].values
    signal_high = ind["signal_high"].values
    signal_low = ind["signal_low"].values

    in_position = False
    bars_in_trade = 0
    entry_high = np.nan
    trade_stop = np.nan

    i = 0
    while i < n:
        if not in_position:
            # A signal on bar i-1 triggers entry at open of bar i.
            if i >= 1 and signal[i - 1]:
                entries.iloc[i] = True
                in_position = True
                bars_in_trade = 0
                entry_high = signal_high[i - 1]
                trade_stop = stop_level[i - 1]
        else:
            bars_in_trade += 1
            exit_now = False

            if close[i] > entry_high:
                exit_now = True
            elif bars_in_trade >= hold_max:
                exit_now = True
            elif not np.isnan(trade_stop) and close[i] < trade_stop:
                exit_now = True

            if exit_now:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0
                entry_high = np.nan
                trade_stop = np.nan
        i += 1

    return entries, exits