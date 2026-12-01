import pandas as pd
import numpy as np

PARAM_SPACE = {
    "sma_largo": (60, 240, "int"),
    "rsi_n": (7, 28, "int"),
    "rsi_entrada": (30.0, 55.0, "float"),
    "stop_atr": (1.0, 4.0, "float"),
    "hold_max": (10, 60, "int"),
}


def _rsi(close, n):
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()
    avg_loss = loss.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = rsi.where(avg_loss != 0.0, 100.0)
    return rsi


def _atr(df, n=14):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()


def indicators(df, sma_largo, rsi_n, rsi_entrada, stop_atr, hold_max):
    close = df["close"]

    sma_long = close.rolling(sma_largo, min_periods=sma_largo).mean()

    lookback = max(int(sma_largo // 4), 1)
    sma_long_ref = sma_long.shift(lookback)
    sma_rising = sma_long > sma_long_ref

    trend_up = (close > sma_long) & sma_rising

    rsi = _rsi(close, rsi_n)

    atr = _atr(df, 14)

    rolling_high_exit = close.rolling(lookback, min_periods=lookback).max()
    prior_rolling_high = rolling_high_exit.shift(1)

    bullish_bar = close > df["open"]

    out = pd.DataFrame(index=df.index)
    out["sma_long"] = sma_long
    out["sma_long_ref"] = sma_long_ref
    out["trend_up"] = trend_up.astype(float)
    out["rsi"] = rsi
    out["atr"] = atr
    out["prior_rolling_high"] = prior_rolling_high
    out["bullish_bar"] = bullish_bar.astype(float)
    return out


def generate_signals(df, sma_largo, rsi_n, rsi_entrada, stop_atr, hold_max):
    close = df["close"]
    open_ = df["open"]

    ind = indicators(df, sma_largo, rsi_n, rsi_entrada, stop_atr, hold_max)

    trend_up = ind["trend_up"].astype(bool)
    rsi = ind["rsi"]
    prior_rolling_high = ind["prior_rolling_high"]
    bullish_bar = close > open_

    entries = trend_up & (rsi < rsi_entrada) & bullish_bar
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    atr = ind["atr"]

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan
    bars_held = 0

    close_vals = close.values
    entries_vals = entries.values
    prior_high_vals = prior_rolling_high.values
    atr_vals = atr.values

    exit_flags = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_held += 1
            target_hit = (
                not np.isnan(prior_high_vals[i]) and close_vals[i] > prior_high_vals[i]
            )
            stop_hit = (
                not np.isnan(entry_atr)
                and close_vals[i] < entry_price - stop_atr * entry_atr
            )
            time_hit = bars_held >= hold_max

            if target_hit or stop_hit or time_hit:
                exit_flags[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan
                bars_held = 0
        else:
            if entries_vals[i] and not np.isnan(atr_vals[i]):
                in_position = True
                entry_price = close_vals[i]
                entry_atr = atr_vals[i]
                bars_held = 0

    exits = pd.Series(exit_flags, index=df.index)

    return entries, exits