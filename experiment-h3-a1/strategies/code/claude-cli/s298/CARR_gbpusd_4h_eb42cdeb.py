import pandas as pd
import numpy as np

PARAM_SPACE = {
    "fast_n": (10, 40, "int"),
    "slow_n": (30, 80, "int"),
    "rsi_n": (7, 21, "int"),
    "rsi_in": (25.0, 45.0, "float"),
    "stop_atr": (1.5, 4.0, "float"),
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


def indicators(df, fast_n, slow_n, rsi_n, rsi_in, stop_atr):
    close = df["close"]

    fast_ma = close.rolling(fast_n).mean()
    slow_ma = close.rolling(slow_n).mean()
    trend_ma = close.rolling(slow_n * 3).mean()

    rsi = _rsi(close, rsi_n)
    atr14 = _atr(df, 14)

    out = pd.DataFrame(index=df.index)
    out["fast_ma"] = fast_ma
    out["slow_ma"] = slow_ma
    out["trend_ma"] = trend_ma
    out["rsi"] = rsi
    out["atr14"] = atr14
    out["carry_bullish"] = slow_ma > trend_ma
    out["pullback"] = close < fast_ma
    out["rsi_extreme"] = rsi <= rsi_in
    return out


def generate_signals(df, fast_n, slow_n, rsi_n, rsi_in, stop_atr):
    close = df["close"]

    ind = indicators(df, fast_n, slow_n, rsi_n, rsi_in, stop_atr)

    carry_bullish_prev = ind["carry_bullish"].shift(1).fillna(False)
    pullback_prev = ind["pullback"].shift(1).fillna(False)
    rsi_extreme_prev = ind["rsi_extreme"].shift(1).fillna(False)

    entries = carry_bullish_prev & pullback_prev & rsi_extreme_prev
    entries = entries.fillna(False)

    fast_ma = ind["fast_ma"]
    atr14 = ind["atr14"]

    n = len(df)
    exits = pd.Series(False, index=df.index)

    hold_max = slow_n
    in_position = False
    entry_idx = -1
    entry_price = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            stop_level = entry_price - stop_atr * atr14.iloc[entry_idx]
            close_above_fast = (
                not pd.isna(fast_ma.iloc[i]) and close.iloc[i] > fast_ma.iloc[i]
            )
            stop_hit = (not pd.isna(stop_level)) and close.iloc[i] < stop_level
            time_hit = bars_held >= hold_max

            if close_above_fast or stop_hit or time_hit:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
            continue

        if entries.iloc[i]:
            in_position = True
            entry_idx = i
            entry_price = df["open"].iloc[i]

    return entries, exits