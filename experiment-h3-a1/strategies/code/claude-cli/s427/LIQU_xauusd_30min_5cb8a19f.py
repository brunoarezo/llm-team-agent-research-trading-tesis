import numpy as np
import pandas as pd

PARAM_SPACE = {
    "dev_atr": (1.0, 3.5, "float"),
    "lookback_mean": (10, 80, "int"),
    "tick_ratio": (1.2, 4.0, "float"),
    "hold_bars": (2, 30, "int"),
}


def _atr(df, period=14):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=period, min_periods=period).mean()
    return atr


def indicators(df, dev_atr, lookback_mean, tick_ratio, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    atr14 = _atr(df, 14)
    bar_range = high - low

    close_pos = (close - low) / bar_range.replace(0.0, np.nan)
    close_pos = close_pos.fillna(1.0)

    sma_close = close.rolling(window=lookback_mean, min_periods=lookback_mean).mean()

    vol_mean50 = volume.rolling(window=50, min_periods=50).mean()
    vol_ratio = volume / vol_mean50.replace(0.0, np.nan)

    lower_band = sma_close - dev_atr * atr14

    out = pd.DataFrame(
        {
            "atr14": atr14,
            "bar_range": bar_range,
            "close_pos": close_pos,
            "sma_close": sma_close,
            "vol_ratio": vol_ratio,
            "lower_band": lower_band,
            "tick_ratio_threshold": pd.Series(tick_ratio, index=df.index),
            "hold_bars": pd.Series(hold_bars, index=df.index),
        },
        index=df.index,
    )
    return out


def generate_signals(df, dev_atr, lookback_mean, tick_ratio, hold_bars):
    ind = indicators(df, dev_atr, lookback_mean, tick_ratio, hold_bars)
    close = df["close"]

    is_capitulation = (
        (ind["close_pos"] < 0.33)
        & (ind["bar_range"] > 1.5 * ind["atr14"])
        & (ind["vol_ratio"] > tick_ratio)
        & (close < ind["lower_band"])
    )

    valid = (
        ind["atr14"].notna()
        & ind["sma_close"].notna()
        & ind["vol_ratio"].notna()
        & ind["lower_band"].notna()
    )
    is_capitulation = is_capitulation & valid

    entries = is_capitulation.shift(1).fillna(False).astype(bool)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    sma_vals = ind["sma_close"].to_numpy()
    close_vals = close.to_numpy()
    entries_vals = entries.to_numpy()
    exits_vals = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position and entries_vals[i]:
            in_position = True
            entry_idx = i
            continue

        if in_position:
            bars_held = i - entry_idx
            sma_i = sma_vals[i]
            revert = (not np.isnan(sma_i)) and (close_vals[i] >= sma_i)
            timed_out = bars_held >= hold_bars

            if revert or timed_out:
                exits_vals[i] = True
                in_position = False
                entry_idx = -1

    exits = pd.Series(exits_vals, index=df.index)

    return entries.astype(bool), exits.astype(bool)