import pandas as pd
import numpy as np

PARAM_SPACE = {
    "pull_n": (5, 40, "int"),
    "atr_n": (5, 30, "int"),
    "atr_mult": (0.5, 3.0, "float"),
    "trend_n": (30, 200, "int"),
    "hold_max": (3, 30, "int"),
}


def _atr(df, atr_n):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(atr_n, min_periods=atr_n).mean()


def indicators(df, pull_n, atr_n, atr_mult, trend_n, hold_max):
    close = df["close"]
    volume = df["volume"]

    atr = _atr(df, atr_n)
    rolling_high = close.rolling(pull_n, min_periods=pull_n).max()
    drawdown = close - rolling_high
    drawdown_threshold = -atr_mult * atr

    trend_ma = close.rolling(trend_n, min_periods=trend_n).mean()
    exit_n = max(2, atr_n // 2)
    exit_ma = close.rolling(exit_n, min_periods=exit_n).mean()

    vol_mean = volume.rolling(atr_n, min_periods=atr_n).mean()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["rolling_high"] = rolling_high
    out["drawdown"] = drawdown
    out["drawdown_threshold"] = drawdown_threshold
    out["trend_ma"] = trend_ma
    out["exit_ma"] = exit_ma
    out["vol_mean"] = vol_mean
    out["volume"] = volume
    return out


def generate_signals(df, pull_n, atr_n, atr_mult, trend_n, hold_max):
    close = df["close"]
    ind = indicators(df, pull_n, atr_n, atr_mult, trend_n, hold_max)

    pullback_extreme = ind["drawdown"] <= ind["drawdown_threshold"]
    above_trend = close > ind["trend_ma"]
    volume_spike = ind["volume"] > ind["vol_mean"]

    entries_raw = pullback_extreme & above_trend & volume_spike
    entries_raw = entries_raw.fillna(False)

    recovered = close > ind["exit_ma"]
    trend_broken = close < ind["trend_ma"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    for i in range(n):
        if not in_position:
            if entries_raw.iloc[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            exit_now = False
            if pd.notna(recovered.iloc[i]) and recovered.iloc[i]:
                exit_now = True
            elif pd.notna(trend_broken.iloc[i]) and trend_broken.iloc[i]:
                exit_now = True
            elif bars_in_trade >= hold_max:
                exit_now = True

            if exit_now:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0

    return entries, exits