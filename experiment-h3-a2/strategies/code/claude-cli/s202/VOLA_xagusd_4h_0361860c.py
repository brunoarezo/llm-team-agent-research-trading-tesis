import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_bars": (2, 10, "int"),
    "k_atr": (0.5, 3.0, "float"),
    "exp_mult": (1.0, 3.0, "float"),
    "ma_n": (5, 30, "int"),
    "hold_max": (3, 30, "int"),
}


def indicators(df, n_bars, k_atr, exp_mult, ma_n, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(14).mean()

    price_change = close - close.shift(n_bars)

    tick_vol_avg_n = volume.rolling(n_bars).mean()
    tick_vol_median_50 = volume.rolling(50).median()
    expansion_ratio = tick_vol_avg_n / tick_vol_median_50

    ma = close.rolling(ma_n).mean()

    out = pd.DataFrame(
        {
            "price_change": price_change,
            "atr": atr,
            "tick_vol_avg_n": tick_vol_avg_n,
            "tick_vol_median_50": tick_vol_median_50,
            "expansion_ratio": expansion_ratio,
            "ma": ma,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_bars, k_atr, exp_mult, ma_n, hold_max):
    ind = indicators(df, n_bars, k_atr, exp_mult, ma_n, hold_max)
    close = df["close"]

    capitulation_drop = ind["price_change"] < (-k_atr * ind["atr"])
    tick_expansion = ind["expansion_ratio"] > exp_mult

    entries = (capitulation_drop & tick_expansion).fillna(False)

    bar_pos = pd.Series(np.arange(len(df)), index=df.index)
    last_entry_pos = bar_pos.where(entries).ffill()
    bars_since_entry = bar_pos - last_entry_pos

    above_ma = close > ind["ma"]
    time_stop = bars_since_entry >= hold_max

    exits = (above_ma.fillna(False)) | (time_stop.fillna(False))
    exits = exits & last_entry_pos.notna()

    return entries, exits