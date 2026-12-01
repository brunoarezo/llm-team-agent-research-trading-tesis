import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_window": (10, 60, "int"),
    "dev_atr": (0.5, 3.0, "float"),
    "vol_mult": (1.0, 3.0, "float"),
    "trend_window": (80, 250, "int"),
    "hold_max": (2, 20, "int"),
}

_ATR_WINDOW = 14


def _atr(df, window):
    high = df["high"]
    low = df["low"]
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(window, min_periods=window).mean()


def indicators(df, ma_window, dev_atr, vol_mult, trend_window, hold_max):
    close = df["close"]
    volume = df["volume"]

    ma = close.rolling(ma_window, min_periods=ma_window).mean()
    atr = _atr(df, _ATR_WINDOW)
    vol_ma = volume.rolling(ma_window, min_periods=ma_window).mean()
    trend_ma = close.rolling(trend_window, min_periods=trend_window).mean()

    deviation_atr = (ma - close) / atr
    vol_ratio = volume / vol_ma

    out = pd.DataFrame(
        {
            "ma": ma,
            "atr": atr,
            "vol_ma": vol_ma,
            "trend_ma": trend_ma,
            "deviation_atr": deviation_atr,
            "vol_ratio": vol_ratio,
        },
        index=df.index,
    )
    return out


def generate_signals(df, ma_window, dev_atr, vol_mult, trend_window, hold_max):
    ind = indicators(df, ma_window, dev_atr, vol_mult, trend_window, hold_max)
    close = df["close"]

    cond_deviation = ind["deviation_atr"] > dev_atr
    cond_volume = ind["vol_ratio"] > vol_mult
    cond_trend = close > ind["trend_ma"]

    raw_entry = (cond_deviation & cond_volume & cond_trend).fillna(False).to_numpy()
    cross_exit = (close > ind["ma"]).fillna(False).to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_trade = 0

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            if cross_exit[i] or bars_in_trade >= hold_max:
                exits[i] = True
                in_position = False
        else:
            if raw_entry[i]:
                entries[i] = True
                in_position = True
                bars_in_trade = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits